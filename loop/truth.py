"""Rubric-v3 truth for the loop's clips, built once (CPU, no API).

Canonical clips (rubric_v3 data/sources.py format) come from the rubric's own adapter `adapt_team_rows`, fed directly
from the stored data instead of a rime22k bundle folder:
  manifest rows   loop/data/records.jsonl (loop/dataset.py) + features.sqlite clips (gender, age_group, scenario, transcript)
  dsp rows        features.sqlite measurements  (the same columns the bundle's dsp.jsonl carries)
  segment rows    features.sqlite segments
  pause rows      features.sqlite pauses
  gt rows         dataset_22k status (GT description + claims_json)  -> the teacher run
Then the rubric's `scripts.build_gt` writes rubrics_v3.jsonl / planted_v3.jsonl / truth_overrides.jsonl.

    rime_grpo/.venv/bin/python loop/truth.py            -> loop/data/truth/{input/clips.jsonl, out/...}
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUBRIC = ROOT / "rime_rubric_v3_scoring_9786" / "code" / "rubric_v3"
FEATURES = ROOT / "rime_grpo" / "dataset" / "features.sqlite"
D22K = ROOT / "dataset_22k" / "dataset_22k.sqlite"
TRUTH = ROOT / "loop" / "data" / "truth"
sys.path.insert(0, str(RUBRIC))
sys.path.insert(0, str(ROOT / "loop"))


def ro(p: Path) -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def build(timestamp: str = "2026-12-01T00:00:00Z") -> dict:
    from dataset import load_records                   # loop/dataset.py
    from data.sources import adapt_team_rows           # rubric_v3/data/sources.py (rubric path is first on sys.path)
    recs = load_records()
    ids = [r["clip_id"] for r in recs]
    f = ro(FEATURES)
    q = ",".join("?" * len(ids))
    clips = {r["clip_id"]: dict(r) for r in f.execute(f"select * from clips where clip_id in ({q})", ids)}
    meas = {r["clip_id"]: dict(r) for r in f.execute(f"select * from measurements where clip_id in ({q})", ids)}
    segs: dict[str, list] = {}
    for r in f.execute(f"select * from segments where clip_id in ({q}) order by clip_id, idx", ids):
        segs.setdefault(r["clip_id"], []).append(dict(r))
    paus: dict[str, list] = {}
    for r in f.execute(f"select * from pauses where clip_id in ({q}) order by clip_id, idx", ids):
        paus.setdefault(r["clip_id"], []).append(dict(r))
    g = ro(D22K)
    gt = {r["clip_id"]: {"clip_id": r["clip_id"], "description": r["description"], "claims_json": r["claims_json"]}
          for r in g.execute(f"select clip_id, description, claims_json from status where clip_id in ({q})", ids)}
    manifest = []
    for r in recs:
        c = clips[r["clip_id"]]
        manifest.append({"clip_id": r["clip_id"], "language": r["language"], "gender": c.get("gender") or "",
                         "age_group": c.get("age_group") or "", "scenario": c.get("scenario") or "",
                         "duration_s": r["duration_s"], "transcript": r["transcript"],
                         "audio_path": str(ROOT / r["wav"])})
    canon = adapt_team_rows(manifest, list(meas.values()),
                            [{"clip_id": k, "segments": v} for k, v in segs.items()],
                            [{"clip_id": k, "pauses": v} for k, v in paus.items()], list(gt.values()))
    inp, out = TRUTH / "input", TRUTH / "out"
    inp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(inp / "clips.jsonl", "w", encoding="utf-8") as fh:
        for c in sorted(canon, key=lambda c: c["clip_id"]):
            fh.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    env = dict(os.environ, BENCH_DATA_ROOT=str(inp), BENCH_OUT_ROOT=str(out), BENCH_JUDGE_BACKEND="lexical")
    res = subprocess.run([sys.executable, "-m", "scripts.build_gt", "--timestamp", timestamp], cwd=str(RUBRIC),
                         env=env, capture_output=True, text=True)
    (TRUTH / "build_gt.log").write_text(res.stdout + res.stderr, encoding="utf-8")
    if res.returncode:
        raise RuntimeError(f"build_gt failed ({res.returncode}): see {TRUTH / 'build_gt.log'}\n{res.stderr[-2000:]}")
    info = {"clips": len(canon), "with_segments": len(segs), "with_pauses": len(paus), "with_teacher": len(gt),
            "out_files": sorted(p.name for p in out.iterdir())}
    (TRUTH / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
