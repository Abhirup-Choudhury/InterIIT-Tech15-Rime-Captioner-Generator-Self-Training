#!/usr/bin/env python3
"""Per-item generator scores from an existing generator_eval results folder (no new inference): CSV clip_id,score,...

score = the per-item total used by repro/gen/compare.py, on generator_eval's point scale (max 8):
    5 x mean share_est over the item's scored samples          (instruction relevance: share of the description's
                                                                checks the audio meets; DSP-measured + judge checks)
  + 2 x distinct speakers among the item's samples / 10         (complete linkage, ECAPA threshold 0.25, pass rule 0.8)
  + max(0, 1 - the item's mean CER)                             (IndicConformer, native script)
Higher is better. Columns: clip_id, score, relevance, diversity, intelligibility, cer, rejected_samples.

    rime_grpo/.venv/bin/python repro/gen/per_item_scores.py --results reports/generator_eval_cap64/g2/dsp/results \
        --out reports/generator_eval_cap64/g2_per_item.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import per_item  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="<eval out>/<generator>/dsp/results (has items/samples.parquet)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = per_item(Path(a.results))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "score", "relevance", "diversity", "intelligibility", "cer", "rejected_samples"])
        for cid in sorted(rows):
            r = rows[cid]
            w.writerow([cid, round(r["total"], 4), round(r["relevance"], 4), round(r["diversity"], 4),
                        round(r["intelligibility"], 4), round(r["cer"], 4), r["rejected"]])
    print(f"wrote {a.out} ({len(rows)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
