#!/usr/bin/env python
"""Build data/index/clip_index.tsv (clip_id -> parquet file, row) and check sample.txt against it.

Run:  .venv/bin/python -I scripts/build_clip_index.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.data.clips import INDEX_PATH, build_index, load_index  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

timer = PhaseTimer(ROOT / "runs" / "build_clip_index", script="build_clip_index")
with timer.stage("scan parquets") as st:
    t0 = time.time()
    n = build_index()
    st["clips"] = n
idx = load_index()
pool = [line.strip() for line in open(ROOT / "sample.txt") if line.strip()]
missing = [c for c in pool if c not in idx]
print(f"indexed {n} clips from {len({v[0] for v in idx.values()})} parquet files in {time.time() - t0:.1f} s "
      f"-> {INDEX_PATH.relative_to(ROOT)}")
print(f"sample.txt: {len(pool)} ids, {len(missing)} not found in the parquets")
sys.exit(1 if missing else 0)
