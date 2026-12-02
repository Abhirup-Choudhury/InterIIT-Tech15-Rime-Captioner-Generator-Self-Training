"""Build final_training_dataset/training_dataset.sqlite: per-clip data to train the captioner.

Tables in the new file:
  training_clips  one row per converted clip (pipeline.status = 'done'), clip_id PRIMARY KEY:
                  all columns of features.clips + features.measurements (a name that collides is prefixed with its
                  table, today only measurements_duration_s) + status, description, describe_flags, claims_json,
                  problems, describe_pv, convert_pv from pipeline.status
  segments        features.segments rows of those clips, verbatim
  pauses          features.pauses rows of those clips, verbatim
Clips in features.skipped are excluded. Nothing else is filtered.

Rules: joins on clip_id only (segments / pauses checked on (clip_id, idx)), never by row order or rowid. Values are
copied by SQL INSERT ... SELECT into columns of the same declared type, so nothing is parsed, re-dumped, rounded,
re-cased or filled. No column or row is added. Sources are opened read-only: features.sqlite directly with mode=ro;
pipeline.sqlite is in WAL mode, so it is copied with its -wal/-shm into _tmp/ and the copy is read (mode=ro).
features.before_no_speech.sqlite and the calls / run_log / build_info tables are not used.

Everything is created inside this folder (dataset/final_training_dataset/):
  training_dataset.sqlite, training_dataset_report.txt, and _tmp/ while building (deleted after a successful build).

Run from dataset/:
  PYTHONIOENCODING=utf-8 uv run python final_training_dataset/build_training_dataset.py [--schema] [--rebuild]
Exit codes: 0 built and verified, 1 a check failed (the DB stays in _tmp/), 2 output exists (use --rebuild).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sqlite3
import sys
import time
from urllib.request import pathname2url

HERE = os.path.dirname(os.path.abspath(__file__))          # dataset/final_training_dataset
SRC_DIR = os.path.dirname(HERE)                             # dataset
FEATURES = os.path.join(SRC_DIR, "features.sqlite")
PIPELINE = os.path.join(SRC_DIR, "pipeline.sqlite")
PIPELINE_FILES = [PIPELINE, PIPELINE + "-wal", PIPELINE + "-shm"]
SOURCE_FILES = [FEATURES] + PIPELINE_FILES
OUT = os.path.join(HERE, "training_dataset.sqlite")
REPORT = os.path.join(HERE, "training_dataset_report.txt")
TMP = os.path.join(HERE, "_tmp")
TMP_DB = os.path.join(TMP, "training_dataset.sqlite")
PIPELINE_COPY = os.path.join(TMP, "pipeline.sqlite")

KEEP_STATUS = "done"                                        # only converted clips (user decision 2026-11-05)
STATUS_COLS = ("status", "description", "describe_flags", "claims_json", "problems", "describe_pv", "convert_pv")

# The source columns this script expects (it stops if a source schema differs).
EXPECT = {
    "clips": ("clip_id", "part", "language", "source", "duration_s", "transcript", "transcript_raw", "gender",
              "age_group", "scenario", "decoded_duration_s", "peak_level"),
    "measurements": ("clip_id", "duration_s", "syllables_per_s", "voice_to_background_db", "clipped",
                     "loudness_change_db", "transcript_tags", "pitch_tracker", "median_pitch_hz", "pitch_p10_hz",
                     "pitch_p90_hz", "pitch_range_semitones", "octave_jumps_fixed", "hnr_db", "jitter_pct", "channel",
                     "background", "room", "noise_floor_below_voice_db", "reverb_decay_ms_per_20db", "praat_error",
                     "channel_room_error", "facts_text", "measure_json"),
    "segments": ("clip_id", "idx", "start_s", "end_s", "duration_ms", "median_pitch_hz", "range_semitones",
                 "final_pitch_move_semitones", "initial_pitch_move_semitones", "level_db_vs_loudest",
                 "syllables_per_s", "onset"),
    "pauses": ("clip_id", "idx", "start_s", "end_s", "duration_ms"),
}
SRC_TABLE = {"c": "f.clips", "m": "f.measurements", "s": "p.status"}                    # attached names
READABLE = {"c": "features.clips", "m": "features.measurements", "s": "pipeline.status"}


# ---------------------------------------------------------------------------------------------------------- helpers
def uri(path: str, mode: str) -> str:
    return "file:" + pathname2url(os.path.abspath(path)) + f"?mode={mode}"


def sha256(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def hashes(paths: list[str]) -> dict[str, str | None]:
    return {p: sha256(p) for p in paths}


def copy_pipeline() -> dict[str, str | None]:
    """pipeline.sqlite + -wal + -shm -> _tmp/ (byte copies); returns the copies' sha256 keyed by the original path."""
    out = {}
    for src in PIPELINE_FILES:
        dst = os.path.join(TMP, os.path.basename(src))
        if os.path.exists(src):
            shutil.copyfile(src, dst)
        out[src] = sha256(dst)
    return out


def table_info(con, db: str, table: str) -> list[dict]:
    return [{"name": r[1], "type": r[2] or "", "notnull": bool(r[3]), "pk": r[5]}
            for r in con.execute(f"PRAGMA {db}.table_info({table})")]


class Spec:
    """Output columns of training_clips: (out_name, source alias c/m/s, source column, type, notnull, pk)."""

    def __init__(self, con):
        info = {t: table_info(con, "f", t) for t in EXPECT}
        for t, want in EXPECT.items():
            have = tuple(c["name"] for c in info[t])
            if have != want:
                sys.exit(f"features.{t} columns differ from what this script expects:\n  have {have}\n  want {want}")
        status = {c["name"]: c for c in table_info(con, "p", "status")}
        missing = [c for c in ("clip_id", "last_error", *STATUS_COLS) if c not in status]
        if missing:
            sys.exit(f"pipeline.status lacks {missing}")
        for db in ("f", "p"):
            enc = con.execute(f"PRAGMA {db}.encoding").fetchone()[0]
            if enc != "UTF-8":
                sys.exit(f"{db} encoding is {enc}, expected UTF-8")

        self.cols: list[tuple[str, str, str, str, bool, bool]] = []
        taken: set[str] = set()
        for c in info["clips"]:
            self._add(c["name"], "c", c, taken, prefix="clips_")
        for c in info["measurements"]:
            if c["name"] != "clip_id":
                self._add(c["name"], "m", c, taken, prefix="measurements_")
        for name in STATUS_COLS:
            self._add(name, "s", status[name], taken, prefix="status_")
        self.renamed = [(READABLE[a] + "." + src, out) for out, a, src, *_ in self.cols if out != src]
        self.child = {t: info[t] for t in ("segments", "pauses")}

    def _add(self, name, alias, col, taken, prefix):
        out = name if name not in taken else prefix + name
        if out in taken:
            sys.exit(f"column name {out} still collides")
        taken.add(out)
        pk = alias == "c" and col["pk"] == 1
        self.cols.append((out, alias, name, col["type"], col["notnull"], pk))

    @property
    def names(self) -> list[str]:
        return [c[0] for c in self.cols]

    def ddl(self) -> list[str]:
        lines, last = [], None
        width = max(len(c[0]) for c in self.cols) + 2
        for i, (out, alias, src, typ, notnull, pk) in enumerate(self.cols):
            if alias != last:
                lines.append(f"    -- {READABLE[alias]}")
                last = alias
            rename = f"   -- {READABLE[alias]}.{src}" if out != src else ""
            comma = "," if i < len(self.cols) - 1 else ""
            lines.append(f"    {out:<{width}}{typ}{' PRIMARY KEY' if pk else ''}{' NOT NULL' if notnull else ''}"
                         f"{comma}{rename}")
        out = ["CREATE TABLE training_clips (\n" + "\n".join(lines) + "\n)"]
        for t, cols in self.child.items():
            width = max(len(c["name"]) for c in cols) + 2
            body = []
            for c in cols:
                fk = " REFERENCES training_clips(clip_id) ON DELETE CASCADE" if c["name"] == "clip_id" else ""
                body.append(f"    {c['name']:<{width}}{c['type']}{' NOT NULL' if c['notnull'] else ''}{fk}")
            pk = [c["name"] for c in sorted((c for c in cols if c["pk"]), key=lambda c: c["pk"])]
            body.append(f"    PRIMARY KEY ({', '.join(pk)})")
            out.append(f"CREATE TABLE {t} (\n" + ",\n".join(body) + "\n)")
        return out


def connect(main_path: str, main_mode: str):
    con = sqlite3.connect(uri(main_path, main_mode), uri=True, isolation_level=None)
    if main_mode == "rwc":
        con.execute("PRAGMA main.encoding = 'UTF-8'")       # before any table exists; same as the sources
    con.execute("ATTACH DATABASE ? AS f", (uri(FEATURES, "ro"),))
    con.execute("ATTACH DATABASE ? AS p", (uri(PIPELINE_COPY, "ro"),))
    return con


# ------------------------------------------------------------------------------------------------------------ build
def build(con, spec: Spec) -> None:
    for stmt in spec.ddl():
        con.execute(stmt)
    sel = ", ".join(f"{a}.{src}" for _, a, src, *_ in spec.cols)
    con.execute("BEGIN")
    con.execute(f"INSERT INTO main.training_clips ({', '.join(spec.names)}) SELECT {sel} "
                "FROM f.clips AS c "
                "JOIN f.measurements AS m ON m.clip_id = c.clip_id "
                "JOIN p.status AS s ON s.clip_id = c.clip_id "
                "WHERE s.status = ? AND c.clip_id NOT IN (SELECT clip_id FROM f.skipped) "
                "ORDER BY c.clip_id", (KEEP_STATUS,))
    for t in ("segments", "pauses"):
        cols = ", ".join(EXPECT[t])
        con.execute(f"INSERT INTO main.{t} ({cols}) SELECT {cols} FROM f.{t} "
                    "WHERE clip_id IN (SELECT clip_id FROM main.training_clips) ORDER BY clip_id, idx")
    con.execute("COMMIT")


# ----------------------------------------------------------------------------------------------------------- verify
class Report:
    def __init__(self):
        self.lines: list[str] = []
        self.failed: list[str] = []

    def __call__(self, line: str = "") -> None:
        self.lines.append(line)

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
        if not ok:
            self.failed.append(name)


def verify(con, spec: Spec, rep: Report) -> None:
    one = lambda sql, *a: con.execute(sql, a).fetchone()[0]
    done = "(SELECT clip_id FROM p.status WHERE status = ?)"

    # 1. row counts
    rep("1. ROW COUNTS")
    for t in ("clips", "measurements", "segments", "pauses", "skipped"):
        rep(f"     source  features.{t:<13}{one(f'SELECT COUNT(*) FROM f.{t}'):>9,}")
    rep(f"     source  pipeline.status      {one('SELECT COUNT(*) FROM p.status'):>9,}   by status: "
        + ", ".join(f"{s}={n:,}" for s, n in con.execute("SELECT status, COUNT(*) FROM p.status GROUP BY 1")))
    n = {t: one(f"SELECT COUNT(*) FROM main.{t}") for t in ("training_clips", "segments", "pauses")}
    for t, v in n.items():
        rep(f"     result  {t:<21}{v:>9,}")
    exp_ids = (f"(SELECT clip_id FROM f.clips WHERE clip_id IN (SELECT clip_id FROM f.measurements) "
               f"AND clip_id IN {done} AND clip_id NOT IN (SELECT clip_id FROM f.skipped))")
    exp = {"training_clips": one(f"SELECT COUNT(*) FROM {exp_ids}", KEEP_STATUS),
           "segments": one(f"SELECT COUNT(*) FROM f.segments WHERE clip_id IN {exp_ids}", KEEP_STATUS),
           "pauses": one(f"SELECT COUNT(*) FROM f.pauses WHERE clip_id IN {exp_ids}", KEEP_STATUS)}
    for t in n:
        rep.check(f"{t} rows == expected (clips ∩ measurements ∩ status='{KEEP_STATUS}' − skipped)",
                  n[t] == exp[t], f"{n[t]:,} vs expected {exp[t]:,}")
    bad = one("SELECT COUNT(*) FROM main.training_clips t JOIN p.status s ON s.clip_id = t.clip_id "
              "WHERE s.status IS NOT ?", KEEP_STATUS)
    bad += one("SELECT COUNT(*) FROM main.training_clips WHERE clip_id IN (SELECT clip_id FROM f.skipped)")
    rep.check(f"no result row has status != '{KEEP_STATUS}' or is in features.skipped", bad == 0, f"{bad} rows")
    rep(f"     by language: " + ", ".join(f"{l}={c:,}" for l, c in con.execute(
        "SELECT language, COUNT(*) FROM main.training_clips GROUP BY 1 ORDER BY 1")))
    rep()

    # 2. excluded clip_ids and why
    rep("2. EXCLUDED CLIP_IDS")
    rows = con.execute(
        "WITH ids AS (SELECT clip_id FROM f.clips UNION SELECT clip_id FROM f.measurements "
        "             UNION SELECT clip_id FROM p.status UNION SELECT clip_id FROM f.skipped) "
        "SELECT i.clip_id, (SELECT reason FROM f.skipped k WHERE k.clip_id = i.clip_id), "
        "       EXISTS (SELECT 1 FROM f.clips c WHERE c.clip_id = i.clip_id), "
        "       EXISTS (SELECT 1 FROM f.measurements m WHERE m.clip_id = i.clip_id), "
        "       (SELECT status FROM p.status s WHERE s.clip_id = i.clip_id), "
        "       (SELECT last_error FROM p.status s WHERE s.clip_id = i.clip_id), "
        "       (SELECT description IS NOT NULL FROM p.status s WHERE s.clip_id = i.clip_id) "
        "FROM ids i WHERE i.clip_id NOT IN (SELECT clip_id FROM main.training_clips) ORDER BY i.clip_id").fetchall()
    kinds: dict[str, int] = {}
    listing, unexplained = [], []
    for cid, skip_reason, in_clips, in_meas, st, last_error, has_desc in rows:
        why = []
        if skip_reason is not None:
            why.append(f"in features.skipped: {skip_reason}")
        if not in_clips:
            why.append("not in clips")
        if not in_meas:
            why.append("not in measurements")
        if st is None:
            why.append("not in status")
        elif st != KEEP_STATUS:
            why.append(f"not converted: pipeline.status='{st}', "
                       f"{'described but no claims_json' if has_desc else 'no description'} ({last_error})")
        if not why:
            unexplained.append(cid)
        for w in why:
            k = ":".join(w.split(":")[:2]) if w.startswith("in features.skipped") else w.split(" (")[0]
            kinds[k] = kinds.get(k, 0) + 1
        listing.append(f"     {cid}  {'; '.join(why) or 'NO REASON'}")
    rep(f"     {len(rows)} clip_ids excluded. Reasons (an id can have several):")
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        rep(f"       {v:5d}  {k}")
    rep.check("every excluded clip_id has a reason", not unexplained, f"{len(unexplained)} without")
    rep("     full list:")
    for line in listing:
        rep(line)
    rep()

    # 3. duplicates
    rep("3. DUPLICATES")
    total, distinct, nulls = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT clip_id), SUM(clip_id IS NULL) FROM main.training_clips").fetchone()
    rep.check("training_clips: no duplicate and no NULL clip_id", total == distinct and not nulls,
              f"{total:,} rows, {distinct:,} distinct, {nulls or 0} NULL")
    for t in ("segments", "pauses"):
        d = one(f"SELECT COUNT(*) FROM (SELECT clip_id, idx FROM main.{t} GROUP BY clip_id, idx HAVING COUNT(*) > 1)")
        rep.check(f"{t}: no duplicate (clip_id, idx)", d == 0, f"{d} duplicated keys")
    rep()

    # 4. exact values, by key, NULL-safe, same typeof
    rep("4. EXACT VALUES (t.col IS NOT src.col OR typeof differs; joined on clip_id / (clip_id, idx))")
    for alias in ("c", "m", "s"):
        cols = [(out, src) for out, a, src, *_ in spec.cols if a == alias]
        sums = ", ".join(f"SUM(t.{o} IS NOT x.{s} OR typeof(t.{o}) IS NOT typeof(x.{s}))" for o, s in cols)
        r = con.execute(f"SELECT COUNT(*), {sums} FROM main.training_clips t "
                        f"JOIN {SRC_TABLE[alias]} x ON x.clip_id = t.clip_id").fetchone()
        joined, mism = r[0], [v or 0 for v in r[1:]]
        rep.check(f"training_clips <- {SRC_TABLE[alias]}: every row found by clip_id", joined == n["training_clips"],
                  f"{joined:,} of {n['training_clips']:,}")
        for (o, s), v in zip(cols, mism):
            rep.check(f"    {o}" + (f" (= {SRC_TABLE[alias]}.{s})" if o != s else ""), v == 0, f"{v} mismatches")
    for t in ("segments", "pauses"):
        cols = EXPECT[t]
        sums = ", ".join(f"SUM(t.{c} IS NOT x.{c} OR typeof(t.{c}) IS NOT typeof(x.{c}))" for c in cols)
        r = con.execute(f"SELECT COUNT(*), {sums} FROM main.{t} t "
                        f"JOIN f.{t} x ON x.clip_id = t.clip_id AND x.idx = t.idx").fetchone()
        joined, mism = r[0], [v or 0 for v in r[1:]]
        rep.check(f"{t} <- f.{t}: every row found by (clip_id, idx)", joined == n[t], f"{joined:,} of {n[t]:,}")
        missing = one(f"SELECT COUNT(*) FROM f.{t} x WHERE x.clip_id IN (SELECT clip_id FROM main.training_clips) "
                      f"AND NOT EXISTS (SELECT 1 FROM main.{t} t WHERE t.clip_id = x.clip_id AND t.idx = x.idx)")
        extra = one(f"SELECT COUNT(*) FROM main.{t} t WHERE NOT EXISTS "
                    f"(SELECT 1 FROM f.{t} x WHERE x.clip_id = t.clip_id AND x.idx = t.idx)")
        orphan = one(f"SELECT COUNT(*) FROM main.{t} WHERE clip_id NOT IN (SELECT clip_id FROM main.training_clips)")
        rep.check(f"{t}: no source row missing, no extra row, no row without a training_clips parent",
                  missing == extra == orphan == 0, f"missing {missing}, extra {extra}, orphan {orphan}")
        for c, v in zip(cols, mism):
            rep.check(f"    {c}", v == 0, f"{v} mismatches")
    rep()

    # 5. claims_json names this row
    rep("5. CLAIMS_JSON")
    r = con.execute(
        "SELECT SUM(description IS NULL), SUM(claims_json IS NULL), SUM(claims_json IS NOT NULL AND NOT json_valid(claims_json)), "
        "SUM(CASE WHEN json_valid(claims_json) THEN json_extract(claims_json, '$.clip_id') IS NOT clip_id END), "
        "SUM(CASE WHEN json_valid(claims_json) THEN json_extract(claims_json, '$.description') IS NOT description END) "
        "FROM main.training_clips").fetchone()
    nd, nc, inv, bad_id, bad_desc = (v or 0 for v in r)
    rep.check("no NULL description, no NULL claims_json", nd == 0 and nc == 0, f"{nd} / {nc}")
    rep.check("claims_json is valid JSON", inv == 0, f"{inv} invalid")
    rep.check("json_extract(claims_json, '$.clip_id') == clip_id", bad_id == 0, f"{bad_id} mismatches")
    rep.check("json_extract(claims_json, '$.description') == description", bad_desc == 0, f"{bad_desc} mismatches")
    rep()


def full_rows(con, rep: Report) -> None:
    rep("7. FULL ROWS (first clip_id of each language; value shown as stored, [typeof])")
    for lang in ("hindi", "tamil"):
        cur = con.execute("SELECT * FROM main.training_clips WHERE language = ? ORDER BY clip_id LIMIT 1", (lang,))
        names = [d[0] for d in cur.description]
        row = cur.fetchone()
        types = con.execute("SELECT " + ", ".join(f"typeof({c})" for c in names)
                            + " FROM main.training_clips WHERE clip_id = ?", (row[0],)).fetchone()
        rep(f"   ---------------- {lang} row: {row[0]} ----------------")
        width = max(len(c) for c in names)
        indent = " " * (3 + width + 2 + 9 + 2)                             # continuation lines of multi-line text
        for c, v, ty in zip(names, row, types):
            text = "NULL" if v is None else str(v)
            text = text.replace("\n", "\n" + indent)
            rep(f"   {c:<{width}}  [{ty:<7}]  {text}")
        rep()


# ------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--schema", action="store_true", help="print the DDL of the new file and exit (writes nothing)")
    ap.add_argument("--rebuild", action="store_true", help="replace an existing output after a successful build")
    a = ap.parse_args()

    if not a.schema and os.path.exists(OUT) and not a.rebuild:
        print(f"{OUT} exists; use --rebuild to replace it")
        return 2
    for p in (FEATURES, PIPELINE):
        if not os.path.isfile(p):
            sys.exit(f"source not found: {p}")
    if os.path.exists(TMP):
        shutil.rmtree(TMP)                                  # our own leftovers from an earlier failed run
    os.makedirs(TMP)
    t0 = time.time()

    print("sha256 of the sources (before) ...", flush=True)
    before = hashes(SOURCE_FILES)
    copies = copy_pipeline()

    if a.schema:
        con = sqlite3.connect("file::memory:", uri=True, isolation_level=None)   # uri=True: ATTACH reads ?mode=ro
        con.execute("ATTACH DATABASE ? AS f", (uri(FEATURES, "ro"),))
        con.execute("ATTACH DATABASE ? AS p", (uri(PIPELINE_COPY, "ro"),))
        spec = Spec(con)
        con.close()
        print(";\n\n".join(spec.ddl()) + ";")
        print(f"\ntraining_clips: {len(spec.cols)} columns; renamed: {spec.renamed or 'none'}")
        shutil.rmtree(TMP)
        return 0

    rep = Report()
    rep(f"training_dataset build report   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    rep(f"script : {os.path.abspath(__file__)}")
    rep(f"sources: {FEATURES} (mode=ro)")
    rep(f"         {PIPELINE} (+ -wal, -shm) copied to {TMP}, the copy opened with mode=ro")
    rep(f"filter : pipeline.status = '{KEEP_STATUS}' (converted clips only), clip_id not in features.skipped")
    rep()

    con = connect(TMP_DB, "rwc")
    spec = Spec(con)
    print("building ...", flush=True)
    build(con, spec)
    print("verifying ...", flush=True)
    rep("SCHEMA")
    for stmt in spec.ddl():
        rep(stmt + ";")
    rep(f"(training_clips: {len(spec.cols)} columns; renamed: "
        + (", ".join(f"{s} -> {o}" for s, o in spec.renamed) or "none") + ")")
    rep()
    verify(con, spec, rep)
    con.close()

    print("sha256 of the sources (after) ...", flush=True)
    after = hashes(SOURCE_FILES)
    rep("6. SHA256 OF THE SOURCE FILES")
    for p in SOURCE_FILES:
        rep(f"     {os.path.basename(p):<22} before {before[p] or 'absent'}")
        rep(f"     {'':<22} after  {after[p] or 'absent'}")
        if p in copies:
            rep(f"     {'':<22} copy   {copies[p] or 'absent'}")
    rep.check("every source file unchanged (sha256 before == after)", before == after)
    rep.check("the pipeline copies are byte-identical to the originals", all(copies[p] == before[p] for p in copies))
    rep()

    con = sqlite3.connect(uri(TMP_DB, "ro"), uri=True)
    con.execute("PRAGMA query_only = 1")
    full_rows(con, rep)
    con.close()

    if rep.failed:
        rep(f"RESULT: FAIL ({len(rep.failed)} checks): {'; '.join(rep.failed)}")
        rep(f"        the built DB is left at {TMP_DB} for inspection; {OUT} was not written")
    else:
        os.replace(TMP_DB, OUT)
        shutil.rmtree(TMP)
        size = os.path.getsize(OUT) / 1e6
        rep(f"RESULT: PASS. All checks passed; written {OUT} ({size:,.0f} MB) in {time.time() - t0:.0f} s; _tmp/ removed")
    with open(REPORT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rep.lines) + "\n")
    print("\n".join(rep.lines))
    print(f"\nreport: {REPORT}")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
