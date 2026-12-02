"""Check the dataset folder (DATA_FORMAT.md) and the captions file before any API call.

    python select/check_inputs.py --dataset DATA --captions CAPTIONS.jsonl --captioner NAME [--sample 200]

Exits non-zero when something required is missing, so run.sh stops before spending anything.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

MANIFEST = ["clip_id", "language", "gender", "age_group", "duration_s", "has_audio", "audio_path", "transcript",
            "description"]
DSP = ["clip_id", "status", "syllables_per_s", "voice_to_background_db", "median_pitch_hz", "pitch_range_semitones",
       "channel", "background", "loudness_change_db", "measure_json"]
SEG = ["start_s", "end_s", "onset", "final_pitch_move_semitones", "median_pitch_hz", "syllables_per_s",
       "level_db_vs_loudest"]


def first(path, n):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if len(out) >= n:
                    break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--captions", required=True)
    ap.add_argument("--captioner", required=True)
    ap.add_argument("--sample", type=int, default=200)
    a = ap.parse_args(argv)
    root, bad = Path(a.dataset), 0

    def report(ok, msg):
        nonlocal bad
        bad += not ok
        print(("PASS " if ok else "FAIL ") + msg)

    mf = root / "manifest.csv"
    report(mf.is_file(), f"manifest.csv in {root}")
    if not mf.is_file():
        return 1
    csv.field_size_limit(1 << 30)
    with open(mf, encoding="utf-8", newline="") as f:
        man = {r["clip_id"]: r for r in csv.DictReader(f)}
    cols = set(next(iter(man.values()))) if man else set()
    miss = [c for c in MANIFEST if c not in cols]
    report(not miss, f"manifest columns ({len(man)} rows)" + (f"; missing {miss}" if miss else ""))
    for name, req in (("gt.jsonl", ["clip_id", "claims_json"]), ("dsp.jsonl", DSP),
                      ("segments.jsonl", ["clip_id", "segments"]), ("pauses.jsonl", ["clip_id", "pauses"])):
        p = root / name
        if not p.is_file():
            report(False, f"{name} present")
            continue
        recs = first(p, a.sample)
        m = sorted({k for r in recs for k in req if k not in r})
        report(not m, f"{name} fields" + (f"; missing {m}" if m else ""))
        if name == "segments.jsonl":
            sm = sorted({k for r in recs for s in r["segments"] for k in SEG if k not in s})
            report(not sm, "segment fields" + (f"; missing {sm}" if sm else ""))
    cp = Path(a.captions)
    report(cp.is_file(), f"captions file {cp}")
    if cp.is_file():
        caps = [json.loads(l) for l in open(cp, encoding="utf-8") if l.strip()]
        miss = sorted({k for r in caps for k in ("clip_id", "model", "description") if k not in r})
        report(not miss, f"captions fields ({len(caps)} rows)" + (f"; missing {miss}" if miss else ""))
        models = sorted({r.get("model") for r in caps})
        report(models == [a.captioner], f"captions model name == CAPTIONER_NAME ({models} vs {a.captioner})")
        unknown = [r["clip_id"] for r in caps if r["clip_id"] not in man]
        report(not unknown, "every caption clip_id is in the dataset" + (f"; {len(unknown)} unknown, e.g. {unknown[:3]}"
                                                                        if unknown else ""))
        ids = [r["clip_id"] for r in caps]
        report(len(ids) == len(set(ids)), "caption clip_ids unique")
    print("OK" if not bad else f"{bad} check(s) failed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
