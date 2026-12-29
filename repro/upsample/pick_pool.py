#!/usr/bin/env python3
"""Pick the clips to rank for upsampling and write the exclusion list that makes evaluate.py score exactly them.

    rime_grpo/.venv/bin/python repro/upsample/pick_pool.py --out runs/upsample/test100 [--pool loop/data/train.txt]
        [--n 100] [--seed 2026]

pool: the training pool of the next round (default loop/data/train.txt, the combined loop's pool from sample_10k).
--n 0 = the whole pool. Only clips the evaluator can score are taken (in the 22k ground truth, audio present, MEASURED
facts present), so evaluate.py --clips N with --exclude-clips <out>/exclude.txt draws exactly these N.
Writes <out>/pool.txt (the N clip ids, sorted) and <out>/exclude.txt (every other ground-truth clip).
"""
import argparse
import gzip
import json
import random
import sqlite3
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GT = REPO / "rime_grpo" / "evaluation" / "ground_truth" / "clips_22k.jsonl.gz"
FEAT = REPO / "rime_grpo" / "dataset" / "features.sqlite"
AUDIO = REPO / "rime_grpo" / "data" / "audio"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True)
ap.add_argument("--pool", default=str(REPO / "loop" / "data" / "train.txt"))
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
if not GT.is_file():
    raise SystemExit(f"{GT} missing: run rime_grpo/.venv/bin/python rime_grpo/evaluation/evaluate.py extract-truth")
gt_ids = [json.loads(l)["clip_id"] for l in gzip.open(GT, "rt", encoding="utf-8")]
has_meas = {r[0] for r in sqlite3.connect(f"file:{FEAT}?mode=ro", uri=True).execute(
    "select clip_id from measurements where measure_json is not null")}
ok = {c for c in gt_ids if c in has_meas and (AUDIO / f"{c}.flac").is_file()}
pool = sorted(set(Path(a.pool).read_text().split()))
usable = [c for c in pool if c in ok]
pick = sorted(random.Random(a.seed).sample(usable, a.n) if 0 < a.n < len(usable) else usable)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "pool.txt").write_text("\n".join(pick) + "\n")
keep = set(pick)
(out / "exclude.txt").write_text("\n".join(c for c in gt_ids if c not in keep) + "\n")
json.dump({"pool_file": str(Path(a.pool).resolve()), "pool": len(pool), "usable": len(usable), "picked": len(pick),
           "seed": a.seed}, open(out / "pool_info.json", "w"), indent=1)
print(f"{len(pick)} clips of {len(usable)} usable in a pool of {len(pool)} -> {out}/pool.txt, exclude.txt")
