"""Build a SQLite database of everything measurable about the clips in ./dataset (the 4 "rime_nb" notebooks, audio
inside parquet files), plus the manifest columns needed for ground-truth generation. No API calls.

Metadata is copied from the parquet rows exactly as it is (NULL when missing; the parquet's '' also becomes NULL). A clip with no transcript at all
(`transcript_raw` and `transcript` both empty) is dropped: it goes into `skipped` and nowhere else. So is a clip whose
audio has no usable speech (no speech segment, or > 20 syllables/s: near-silent audio; reason `no_speech`).
All numbers come from the DSP functions in describe_clip.py (_resample, analyse = measure + channel_room,
facts_text), so the database holds exactly what the description pipeline would tell the model.

Tables
    clips         one row per kept clip: the 10 manifest columns + decoded duration and peak level
    measurements  one row per clip: scalar DSP measurements, the MEASURED block (facts_text), the full dict as JSON
    segments      one row per speech segment (phrase)
    pauses        one row per pause of 200 ms or more
    skipped       clips not stored, with the reason (no_transcript / error:<Exception>)
    build_info    one row per run of this script

Resumable: clips already in `clips` or `skipped` are not processed again; a parquet file whose rows are all done is
not opened. One worker process per parquet file; only the main process writes to the database.

Run:  PYTHONIOENCODING=utf-8 uv run python build_dataset_features.py [--dataset-dir dataset]
          [--db dataset/features.sqlite] [--part nb1_part_001] [--limit N] [--workers N] [--rebuild] [-q]
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import io
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from helper import dsp_helper as fdb
import describe_clip as dc

DATASET_DIR = "dataset"
DB_PATH = os.path.join(DATASET_DIR, "features.sqlite")
KEPT_COLS = ["clip_id", "part", "language", "source", "duration_s", "transcript", "transcript_raw", "gender",
             "age_group", "scenario"]
READ_COLS = KEPT_COLS + ["original_sample_rate", "audio_flac"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    clip_id              TEXT PRIMARY KEY,
    -- manifest columns, copied from the parquet row as they are (NULL when missing)
    part                 TEXT,
    language             TEXT,
    source               TEXT,
    duration_s           REAL,
    transcript           TEXT,
    transcript_raw       TEXT,
    gender               TEXT,
    age_group            TEXT,
    scenario             TEXT,
    -- from the decoded audio (16 kHz mono)
    decoded_duration_s   REAL,
    peak_level           REAL            -- max |sample|, full scale = 1.0
);

CREATE TABLE IF NOT EXISTS measurements (
    clip_id                     TEXT PRIMARY KEY REFERENCES clips(clip_id) ON DELETE CASCADE,
    duration_s                  REAL,
    syllables_per_s             REAL,
    voice_to_background_db      INTEGER,
    clipped                     INTEGER,
    loudness_change_db          REAL,
    transcript_tags             TEXT,   -- JSON list
    pitch_tracker               TEXT,   -- praat / numpy
    median_pitch_hz             INTEGER,
    pitch_p10_hz                INTEGER,
    pitch_p90_hz                INTEGER,
    pitch_range_semitones       REAL,
    octave_jumps_fixed          INTEGER,
    hnr_db                      REAL,
    jitter_pct                  REAL,
    channel                     TEXT,
    background                  TEXT,
    room                        TEXT,
    noise_floor_below_voice_db  INTEGER,
    reverb_decay_ms_per_20db    INTEGER,
    praat_error                 TEXT,
    channel_room_error          TEXT,
    facts_text                  TEXT,   -- the MEASURED block exactly as the pipeline sends it
    measure_json                TEXT    -- the full measurement dict
);

CREATE TABLE IF NOT EXISTS segments (
    clip_id                      TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    idx                          INTEGER NOT NULL,
    start_s                      REAL,
    end_s                        REAL,
    duration_ms                  INTEGER,
    median_pitch_hz              INTEGER,
    range_semitones              REAL,
    final_pitch_move_semitones   REAL,
    initial_pitch_move_semitones REAL,
    level_db_vs_loudest          REAL,
    syllables_per_s              REAL,
    onset                        TEXT,
    PRIMARY KEY (clip_id, idx)
);

CREATE TABLE IF NOT EXISTS pauses (
    clip_id      TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    idx          INTEGER NOT NULL,
    start_s      REAL,
    end_s        REAL,
    duration_ms  INTEGER,
    PRIMARY KEY (clip_id, idx)
);

CREATE TABLE IF NOT EXISTS skipped (
    clip_id      TEXT PRIMARY KEY,
    part         TEXT,
    reason       TEXT NOT NULL           -- no_transcript | no_speech: <why> | error:<ExceptionName>: <message>
);

CREATE TABLE IF NOT EXISTS build_info (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    built_at                TEXT,
    n_files                 INTEGER,
    n_clips                 INTEGER,
    n_skipped               INTEGER,
    seconds                 REAL,
    workers                 INTEGER,
    parselmouth_available   INTEGER,
    describe_clip_mtime     TEXT,
    dataset_dir             TEXT
);
"""


# ---------------------------------------------------------------------------------------------------------------- helpers
def parquet_files(dataset_dir: str, part: str | None = None) -> list[str]:
    """All parquet files under dataset/part*/rime_nb*/parts/, optionally only those whose stem matches `part`
    (a name like nb1_part_001 or a glob like nb1_*)."""
    files = sorted(glob.glob(os.path.join(dataset_dir, "part*", "rime_nb*", "parts", "*.parquet")))
    if part:
        pat = part if any(c in part for c in "*?[") else part.removesuffix(".parquet")
        files = [f for f in files if fnmatch.fnmatch(os.path.splitext(os.path.basename(f))[0], pat)]
    return files


def connect(db: str, rebuild: bool = False) -> sqlite3.Connection:
    if rebuild and os.path.exists(db):
        os.remove(db)
    os.makedirs(os.path.dirname(os.path.abspath(db)), exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def done_ids(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("SELECT clip_id FROM clips UNION SELECT clip_id FROM skipped")}


def kept_value(v):
    """A manifest value as stored: unchanged, except that an empty string (how the parquet marks a missing
    age_group / scenario / ...) becomes NULL."""
    return None if isinstance(v, str) and v == "" else v


def transcript_of(row: dict) -> str:
    """What the pipeline feeds measure(): transcript_raw, else transcript; '' when both are missing."""
    return (row.get("transcript_raw") or "").strip() or (row.get("transcript") or "").strip()


class NoSpeech(Exception):
    """The audio has (almost) no speech: measure() found no speech segment, or the syllable rate is impossible."""


MAX_SYLLABLES_PER_S = 20.0      # normal clips top out at ~18; above this the clip is near-silent (rate ~ n / ~0 s)


def no_speech_reason(f: dict) -> str | None:
    """Why the measurements of `f` are unusable, or None. Catches near-silent audio (e.g. a lone click in a digital
    silence), where measure() divides the syllable count by ~0 s of speech and reports millions of syllables/s."""
    if not f.get("speech_segments_s"):
        return "no speech segment found"
    if (f.get("syllables_per_s") or 0) > MAX_SYLLABLES_PER_S:
        return f"{f['syllables_per_s']} syllables/s (above {MAX_SYLLABLES_PER_S:.0f}, near-silent audio)"
    return None


# ---------------------------------------------------------------------------------------------------------------- one clip
def analyse_row(row: dict) -> dict:
    """Everything stored for one parquet row, computed the way describe_clip.process_clip does it. Raises on bad audio."""
    clip_id = row["clip_id"]
    y, sr = dc.sf.read(io.BytesIO(row["audio_flac"]), dtype="float32", always_2d=True)
    y = dc._resample(y.mean(axis=1), int(sr))
    if len(y) < 1600:
        raise RuntimeError("audio shorter than 0.1 s")
    sr_file = row.get("original_sample_rate")
    f = dc.analyse(y, int(sr_file) if sr_file else int(sr), transcript_of(row))
    why = no_speech_reason(f)
    if why:
        raise NoSpeech(why)

    clip = {**{k: kept_value(row.get(k)) for k in KEPT_COLS},
            "decoded_duration_s": round(len(y) / dc.SR, 3), "peak_level": round(float(np.abs(y).max()), 4)}
    m = {"clip_id": clip_id, **{k: fdb._plain(f.get(k)) for k in fdb.MEASUREMENT_COLS},
         "transcript_tags": fdb._json(f.get("transcript_tags") or []),
         "pitch_tracker": "praat" if dc.parselmouth is not None and "praat_error" not in f else "numpy",
         "facts_text": dc.facts_text(f), "measure_json": fdb._json(f)}
    segs = [{"clip_id": clip_id, "idx": i, **{k: fdb._plain(g.get(k)) for k in fdb.SEGMENT_COLS}}
            for i, g in enumerate(f.get("segments", []))]
    pauses = [{"clip_id": clip_id, "idx": i, "start_s": a, "end_s": b, "duration_ms": int(round(1000 * (b - a)))}
              for i, (a, b) in enumerate(f.get("pauses_s", []))]
    return {"clip": clip, "measurements": m, "segments": segs, "pauses": pauses}


# ---------------------------------------------------------------------------------------------------------------- one file
def process_file(path: str, skip: frozenset[str], limit: int | None = None) -> dict:
    """Worker: analyse every row of one parquet file that is not in `skip` (at most `limit` of them).
    Returns {"records": [...], "skipped": [(clip_id, part, reason)], "n_rows": int, "seconds": float}."""
    import pyarrow.parquet as pq
    t0 = time.perf_counter()
    rows = pq.read_table(path, columns=READ_COLS).to_pylist()
    records, skipped, n_done = [], [], 0
    for row in rows:
        cid = row["clip_id"]
        if cid in skip:
            n_done += 1
            continue
        if limit is not None and len(records) + len(skipped) >= limit:
            break
        if not transcript_of(row):
            skipped.append((cid, row.get("part"), "no_transcript"))
            continue
        try:
            records.append(analyse_row(row))
        except NoSpeech as e:
            skipped.append((cid, row.get("part"), f"no_speech: {e}"))
        except Exception as e:
            skipped.append((cid, row.get("part"), f"error:{type(e).__name__}: {str(e)[:200]}"))
    return {"path": path, "records": records, "skipped": skipped, "n_rows": len(rows), "n_done": n_done,
            "seconds": time.perf_counter() - t0}


def store(con: sqlite3.Connection, res: dict) -> None:
    """Insert one file's results in one transaction."""
    with con:
        for rec in res["records"]:
            fdb._insert(con, "clips", [rec["clip"]])
            fdb._insert(con, "measurements", [rec["measurements"]])
            fdb._insert(con, "segments", rec["segments"])
            fdb._insert(con, "pauses", rec["pauses"])
        con.executemany("INSERT OR REPLACE INTO skipped (clip_id, part, reason) VALUES (?, ?, ?)", res["skipped"])


# ---------------------------------------------------------------------------------------------------------------- run
def build(dataset_dir: str = DATASET_DIR, db: str = DB_PATH, part: str | None = None, limit: int | None = None,
          workers: int | None = None, rebuild: bool = False, quiet: bool = False) -> dict:
    t0 = time.perf_counter()
    files = parquet_files(dataset_dir, part)
    if not files:
        raise SystemExit(f"no parquet files under {dataset_dir}" + (f" matching {part}" if part else ""))
    con = connect(db, rebuild)
    done = frozenset(done_ids(con))
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    dc.log(f"{len(files)} parquet file(s) in {dataset_dir}; {len(done):,} clip(s) already in {db}; "
           f"{workers} worker(s)" + (f"; limit {limit}" if limit else ""))

    n_clips = n_skipped = n_files = 0
    remaining = limit
    # Files are handed to the pool in order; with --limit, the main process stops submitting once the cap is reached.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending, it = {}, iter(files)

        def submit_next():
            nonlocal remaining
            if remaining is not None and remaining <= 0:
                return
            for path in it:
                fut = pool.submit(process_file, path, done, remaining)
                pending[fut] = path
                return

        for _ in range(workers):
            submit_next()
        while pending:
            fut = next(as_completed(pending))
            path = pending.pop(fut)
            res = fut.result()
            new = len(res["records"]) + len(res["skipped"])
            if remaining is not None:
                remaining -= new
            if new:
                store(con, res)
            n_clips += len(res["records"]); n_skipped += len(res["skipped"]); n_files += 1
            if not quiet:
                per = res["seconds"] / new if new else 0.0
                left = res["n_rows"] - new - res["n_done"]
                dc.log(f"{os.path.basename(path)}: {res['n_rows']} rows, +{len(res['records'])} stored, "
                       f"{len(res['skipped'])} skipped, {res['n_done']} already done"
                       + (f", {left} not reached (limit)" if left else "")
                       + f", {res['seconds']:.1f} s ({per:.3f} s/clip)  [{n_files}/{len(files)} files]", 1)
            submit_next()
    secs = time.perf_counter() - t0
    with con:
        con.execute("INSERT INTO build_info (built_at, n_files, n_clips, n_skipped, seconds, workers, "
                    "parselmouth_available, describe_clip_mtime, dataset_dir) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (time.strftime("%Y-%m-%d %H:%M:%S"), n_files, n_clips, n_skipped, round(secs, 2), workers,
                     int(dc.parselmouth is not None),
                     time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(dc.__file__))), dataset_dir))
    total = con.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
    total_skipped = con.execute("SELECT COUNT(*) FROM skipped").fetchone()[0]
    con.close()
    dc.log(f"stored {n_clips:,} new clip(s), skipped {n_skipped:,}, in {secs:.1f} s -> {db} "
           f"(now {total:,} clips, {total_skipped:,} skipped)")
    return {"stored": n_clips, "skipped": n_skipped, "files": n_files, "db": db, "seconds": secs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-dir", default=DATASET_DIR)
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--part", help="only parquet files whose name matches (e.g. nb1_part_001 or 'nb1_*')")
    ap.add_argument("--limit", type=int, help="process at most this many new clips this run")
    ap.add_argument("--workers", type=int, help="worker processes (default: cpu count - 2)")
    ap.add_argument("--rebuild", action="store_true", help="delete the database file first")
    ap.add_argument("-q", "--quiet", action="store_true", help="no per-file lines")
    a = ap.parse_args()
    build(a.dataset_dir, a.db, a.part, a.limit, a.workers, a.rebuild, a.quiet)


if __name__ == "__main__":
    main()
