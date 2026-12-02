"""Build a SQLite database of everything measurable about the clips in ./audio, plus the manifest metadata that goes
into the ground-truth description prompt. No API calls.

All numbers come from the functions in describe_clip.py (load, measure, channel_room, facts_text, meta_from_row,
speaker_prompt_parts), so the database holds exactly what the description pipeline tells the model.

Tables
    clips         one row per audio file: file info, every manifest column, the derived prompt metadata
    measurements  one row per clip: the scalar DSP measurements, the MEASURED block (facts_text), the full dict as JSON
    segments      one row per speech segment (phrase): pitch, pitch movement, pace, level, onset
    pauses        one row per pause of 200 ms or more
    build_info    one row per run of this script

Run:  PYTHONIOENCODING=utf-8 uv run python -m helper.dsp_helper [--audio-dir audio] [--manifest audio/manifest.csv]
                                                                 [--db audio/clips.sqlite] [--rebuild] [-q]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sqlite3
import sys
import time

import numpy as np

import describe_clip as dc

DB_PATH = os.path.join(dc.AUDIO_DIR, "clips.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    clip_id              TEXT PRIMARY KEY,
    -- file
    file_path            TEXT NOT NULL,
    file_ext             TEXT,
    file_size_bytes      INTEGER,
    format               TEXT,
    subtype              TEXT,
    channels             INTEGER,
    file_sample_rate_hz  INTEGER,
    decoded_duration_s   REAL,          -- after decoding to 16 kHz mono
    peak_level           REAL,          -- max |sample|, full scale = 1.0
    -- manifest (columns as in audio/manifest.csv; NULL when the clip is not in it)
    in_manifest          INTEGER NOT NULL,
    language             TEXT,
    source               TEXT,
    manifest_path        TEXT,
    manifest_duration    REAL,
    manifest_sr          INTEGER,
    transcript           TEXT,
    transcript_raw       TEXT,          -- unmodified; this is what the prompt gets
    speaker_id           TEXT,
    gender               TEXT,
    age_raw              TEXT,
    age_group            TEXT,
    state                TEXT,
    district             TEXT,
    extra                TEXT,          -- raw JSON
    -- pulled out of `extra`
    pincode              TEXT,
    stay_years           TEXT,
    reference_image      TEXT,
    utterance_seq_id     INTEGER,
    -- metadata as the prompt uses it (describe_clip.meta_from_row / speaker_prompt_parts)
    meta_language        TEXT,
    meta_gender          TEXT,
    meta_age             TEXT,
    meta_age_range       TEXT,
    speaker_given        TEXT,          -- the SPEAKER METADATA block (stated as given)
    speaker_listen       TEXT           -- what the model is told to judge by listening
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
    facts_text                  TEXT,   -- the MEASURED block exactly as sent to the model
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

CREATE TABLE IF NOT EXISTS build_info (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    built_at                TEXT,
    n_clips                 INTEGER,
    n_failed                INTEGER,
    parselmouth_available   INTEGER,
    scipy_available         INTEGER,
    describe_clip_mtime     TEXT,
    audio_dir               TEXT,
    manifest_path           TEXT
);
"""

MEASUREMENT_COLS = ["duration_s", "syllables_per_s", "voice_to_background_db", "clipped", "loudness_change_db",
                    "median_pitch_hz", "pitch_p10_hz", "pitch_p90_hz", "pitch_range_semitones", "octave_jumps_fixed",
                    "hnr_db", "jitter_pct", "channel", "background", "room", "noise_floor_below_voice_db",
                    "reverb_decay_ms_per_20db", "praat_error", "channel_room_error"]
SEGMENT_COLS = ["start_s", "end_s", "duration_ms", "median_pitch_hz", "range_semitones", "final_pitch_move_semitones",
                "initial_pitch_move_semitones", "level_db_vs_loudest", "syllables_per_s", "onset"]


# ---------------------------------------------------------------------------------------------------------------- helpers
def _json(o) -> str:
    return json.dumps(o, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def _num(v, cast):
    try:
        return cast(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _plain(v):
    """numpy scalars / bools -> plain Python for sqlite."""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return v.item() if hasattr(v, "item") else v


def audio_files(audio_dir: str) -> list[str]:
    return sorted(os.path.join(d, x) for d, _, fs in os.walk(audio_dir) for x in fs if x.lower().endswith(dc.AUDIO_EXT))


def read_manifest(path: str) -> dict[str, dict]:
    if not os.path.isfile(path):
        dc.log(f"manifest not found: {path} (all clips stored without metadata)")
        return {}
    with open(path, encoding="utf-8", newline="") as fh:
        return {r["clip_id"]: r for r in csv.DictReader(fh) if r.get("clip_id")}


def connect(db: str, rebuild: bool = False) -> sqlite3.Connection:
    if rebuild and os.path.exists(db):
        os.remove(db)
    os.makedirs(os.path.dirname(os.path.abspath(db)), exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


# ---------------------------------------------------------------------------------------------------------------- one clip
def analyse_clip(path: str, row: dict) -> dict:
    """Everything stored for one clip, computed the way describe_clip.process_clip does it (steps 1-5)."""
    clip_id = os.path.splitext(os.path.basename(path))[0]
    meta = dc.meta_from_row(clip_id, row)

    info = {}
    if dc.sf is not None:
        try:
            i = dc.sf.info(path)
            info = {"format": i.format, "subtype": i.subtype, "channels": i.channels}
        except Exception:
            pass
    y, sr_file = dc.load(path)
    if y is None or len(y) < 1600:
        raise RuntimeError("could not decode the audio (or it is shorter than 0.1 s)")

    f = dc.measure(y, sr_file, meta.transcript_raw)
    try:
        f.update(dc.channel_room(y, f["speech_segments_s"], sr_file))
    except Exception as e:
        f["channel_room_error"] = type(e).__name__
    speaker_given, speaker_listen, _ = dc.speaker_prompt_parts(meta)

    try:
        extra = json.loads(row.get("extra") or "{}")
    except json.JSONDecodeError:
        extra = {}
    r = lambda k: (row.get(k) or None) if row else None

    clip = {
        "clip_id": clip_id, "file_path": path.replace("\\", "/"), "file_ext": os.path.splitext(path)[1].lower(),
        "file_size_bytes": os.path.getsize(path), **{k: info.get(k) for k in ("format", "subtype", "channels")},
        "file_sample_rate_hz": sr_file, "decoded_duration_s": round(len(y) / dc.SR, 3),
        "peak_level": round(float(np.abs(y).max()), 4),
        "in_manifest": int(bool(row)), "language": r("language"), "source": r("source"), "manifest_path": r("path"),
        "manifest_duration": _num(r("duration"), float), "manifest_sr": _num(r("sr"), int),
        "transcript": r("transcript"), "transcript_raw": row.get("transcript_raw") if row else None,
        "speaker_id": r("speaker_id"), "gender": r("gender"), "age_raw": r("age_raw"), "age_group": r("age_group"),
        "state": r("state"), "district": r("district"), "extra": r("extra"),
        "pincode": extra.get("pincode"), "stay_years": extra.get("stay(years)"),
        "reference_image": extra.get("referenceImage"), "utterance_seq_id": _num(extra.get("UtteranceSequenceID"), int),
        "meta_language": meta.language, "meta_gender": meta.gender, "meta_age": meta.age,
        "meta_age_range": meta.age_range, "speaker_given": speaker_given.strip() or None,
        "speaker_listen": speaker_listen.strip().rstrip(",") or None,
    }
    m = {"clip_id": clip_id, **{k: _plain(f.get(k)) for k in MEASUREMENT_COLS},
         "transcript_tags": _json(f.get("transcript_tags") or []),
         "pitch_tracker": "praat" if dc.parselmouth is not None and "praat_error" not in f else "numpy",
         "facts_text": dc.facts_text(f), "measure_json": _json(f)}
    segs = [{"clip_id": clip_id, "idx": i, **{k: _plain(g.get(k)) for k in SEGMENT_COLS}}
            for i, g in enumerate(f.get("segments", []))]
    pauses = [{"clip_id": clip_id, "idx": i, "start_s": a, "end_s": b, "duration_ms": int(round(1000 * (b - a)))}
              for i, (a, b) in enumerate(f.get("pauses_s", []))]
    return {"clip": clip, "measurements": m, "segments": segs, "pauses": pauses, "f": f}


def _insert(con: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    if rows:
        cols = list(rows[0])
        con.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                        [[x[c] for c in cols] for x in rows])


def store(con: sqlite3.Connection, rec: dict) -> None:
    """Replace this clip's rows (clips + measurements + segments + pauses) in one transaction."""
    with con:
        con.execute("DELETE FROM clips WHERE clip_id = ?", (rec["clip"]["clip_id"],))   # cascades to the rest
        _insert(con, "clips", [rec["clip"]])
        _insert(con, "measurements", [rec["measurements"]])
        _insert(con, "segments", rec["segments"])
        _insert(con, "pauses", rec["pauses"])


# ---------------------------------------------------------------------------------------------------------------- run
def build(audio_dir: str = dc.AUDIO_DIR, manifest: str = dc.MANIFEST_PATH, db: str = DB_PATH,
          rebuild: bool = False, quiet: bool = False) -> dict:
    t0 = time.perf_counter()
    files = audio_files(audio_dir)
    rows = read_manifest(manifest)
    dc.log(f"{len(files)} audio file(s) in {audio_dir}; manifest {manifest}: {len(rows):,} row(s); db {db}")
    con = connect(db, rebuild)
    ok, failed = [], []
    for path in files:
        cid = os.path.splitext(os.path.basename(path))[0]
        try:
            rec = analyse_clip(path, rows.get(cid, {}))
            store(con, rec)
            ok.append(cid)
            if not quiet:
                c, m = rec["clip"], rec["measurements"]
                dc.log(f"{cid}: {c['language'] or '?'}, {c['meta_gender'] or '?'}, {c['decoded_duration_s']:.2f} s, "
                       f"pitch {m['median_pitch_hz']} Hz, {m['syllables_per_s']} syl/s, "
                       f"{len(rec['segments'])} seg, {len(rec['pauses'])} pause(s)"
                       + ("" if c["in_manifest"] else "  [not in manifest]"), 1)
        except Exception as e:
            failed.append((cid, f"{type(e).__name__}: {e}"))
            dc.log(f"{cid}: FAILED {type(e).__name__}: {str(e)[:200]}", 1)
    with con:
        con.execute("INSERT INTO build_info (built_at, n_clips, n_failed, parselmouth_available, scipy_available, "
                    "describe_clip_mtime, audio_dir, manifest_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (time.strftime("%Y-%m-%d %H:%M:%S"), len(ok), len(failed), int(dc.parselmouth is not None),
                     int(importlib.util.find_spec("scipy") is not None),
                     time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(dc.__file__))),
                     audio_dir, manifest))
    con.close()
    dc.log(f"stored {len(ok)} clip(s), {len(failed)} failed, in {time.perf_counter() - t0:.2f} s -> {db}")
    return {"stored": ok, "failed": failed, "db": db}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--audio-dir", default=dc.AUDIO_DIR)
    ap.add_argument("--manifest", default=dc.MANIFEST_PATH)
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--rebuild", action="store_true", help="delete the database file first")
    ap.add_argument("-q", "--quiet", action="store_true", help="no per-clip lines")
    a = ap.parse_args()
    res = build(a.audio_dir, a.manifest, a.db, a.rebuild, a.quiet)
    sys.exit(1 if res["failed"] and not res["stored"] else 0)


if __name__ == "__main__":
    main()
