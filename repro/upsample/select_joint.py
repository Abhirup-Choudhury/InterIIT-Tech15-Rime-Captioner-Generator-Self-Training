#!/usr/bin/env python3
"""Targeted resampling for the next round: for EACH model (captioner, generator) rank the pool clips by that model's
score, upsample its weakest share and remove its easiest share; write the next round's training manifest.

    rime_grpo/.venv/bin/python repro/upsample/select_joint.py --pool runs/upsample/test100/pool.txt \
        --captioner-scores <scores_sorted.csv from captioner_upsampling/select/select_upsample.py> \
        [--generator-scores <csv: clip_id,generator_score>] --out runs/upsample/test100/selection \
        [--up 0.05] [--drop 0.05] [--factor 2]

Rule (per model, over the clips that model scored; ties broken by clip_id, so it is deterministic):
  bottom ceil(up * n)   -> "upsample" (repeat = factor)
  top    ceil(drop * n) -> "remove"   (repeat = 0)
  A clip one model wants upsampled is upsampled even if the other model would remove it (weak spots win).
  A clip a model did not score is neither upsampled nor removed by that model.
Outputs in --out:
  next_round_manifest.csv  one row per pool clip: repeat, action, reasons, both scores and percentiles, and the
                           source and labeler of the clip (dataset, transcript, reference description, claims, scores)
  next_round_expanded.txt  one clip_id per training copy (removed clips absent, upsampled ones `factor` times)
  selection_info.json      counts per model and action, thresholds, settings, input hashes
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "rime_grpo" / "dataset" / "features.sqlite"
PIPE = REPO / "rime_grpo" / "dataset" / "pipeline.sqlite"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def read_scores(path: Path, col: str) -> dict[str, float]:
    with open(path, encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if col not in (rows.fieldnames or []) and "score" in (rows.fieldnames or []):
            col = "score"                    # repro/gen/per_item_scores.py writes clip_id,score,...
        return {r["clip_id"]: float(r[col]) for r in rows if r.get(col) not in (None, "")}


def rank(scores: dict[str, float], up: float, drop: float) -> tuple[set, set, dict, dict]:
    asc = sorted(scores, key=lambda c: (scores[c], c))
    n = len(asc)
    n_up, n_drop = (math.ceil(up * n), math.ceil(drop * n)) if n else (0, 0)
    n_drop = min(n_drop, n - n_up)
    lo, hi = set(asc[:n_up]), set(asc[n - n_drop:]) if n_drop else set()
    pct = {c: round(100.0 * i / max(n - 1, 1), 1) for i, c in enumerate(asc)}       # 0 = weakest, 100 = easiest
    thr = {"n": n, "n_up": n_up, "n_drop": n_drop,
           "up_at_or_below": scores[asc[n_up - 1]] if n_up else None,
           "drop_at_or_above": scores[asc[n - n_drop]] if n_drop else None}
    return lo, hi, pct, thr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--captioner-scores", required=True, help="scores_sorted.csv (column captioner_score)")
    ap.add_argument("--generator-scores", default="", help="csv with clip_id,generator_score")
    ap.add_argument("--out", required=True)
    ap.add_argument("--up", type=float, default=0.05)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--captioner-name", default="", help="for the manifest's score_labeler column")
    ap.add_argument("--generator-name", default="")
    a = ap.parse_args()
    pool = [c for c in Path(a.pool).read_text().split() if c]
    models = {"captioner": read_scores(Path(a.captioner_scores), "captioner_score")}
    if a.generator_scores:
        models["generator"] = read_scores(Path(a.generator_scores), "generator_score")
    sel = {m: rank({c: s for c, s in sc.items() if c in set(pool)}, a.up, a.drop) for m, sc in models.items()}

    feat = sqlite3.connect(f"file:{FEAT}?mode=ro", uri=True)
    meta = {r[0]: r[1:] for r in feat.execute("select clip_id, language, source, gender, age_group, duration_s "
                                              "from clips")}
    pipe = sqlite3.connect(f"file:{PIPE}?mode=ro", uri=True)
    desc_pv = {r[0]: r[1] for r in pipe.execute("select clip_id, describe_pv from status")}

    rows, expanded = [], []
    for c in sorted(pool):
        ups = [m for m in sel if c in sel[m][0]]
        drops = [m for m in sel if c in sel[m][1]]
        if ups:
            action, rep = "upsample", a.factor
        elif drops:
            action, rep = "remove", 0
        else:
            action, rep = "keep", 1
        reasons = [f"{m}: bottom {a.up:.0%}" for m in ups] + [f"{m}: top {a.drop:.0%}" for m in drops]
        lang, src, gender, age, dur = meta.get(c, (None,) * 5)
        row = {"clip_id": c, "repeat": rep, "action": action, "reasons": "; ".join(reasons),
               "language": lang, "duration_s": dur, "gender": gender, "age_group": age}
        for m in sel:
            row[f"{m}_score"] = models[m].get(c)
            row[f"{m}_percentile"] = sel[m][2].get(c)
        row.update({
            "audio_source": f"{src} (human speech; 16 kHz FLAC from the dataset)",
            "transcript_labeler": f"{src} dataset transcript",
            "reference_description_labeler": f"qwen/qwen3.8-omni-flash describe pipeline (describe_pv "
                                             f"{desc_pv.get(c, '?')}), rime_grpo/dataset/pipeline.sqlite",
            "reference_claims_labeler": "rubric converter deepseek/deepseek-v4-flash-0731 prompt v7 (dataset_22k)",
            "captioner_score_labeler": f"{a.captioner_name or 'captioner'} caption -> converter deepseek-v4-flash-0731 "
                                       f"v7 -> rubric_v3 raw clip score x10 (lexical judge)",
        })
        if "generator" in sel:
            row["generator_score_labeler"] = (f"{a.generator_name or 'generator'} render of the reference description "
                                              f"-> generator_eval (DSP relevance + IndicConformer CER)")
        rows.append(row)
        expanded += [c] * rep

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "next_round_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "next_round_expanded.txt").write_text("\n".join(expanded) + "\n")
    counts = {k: sum(r["action"] == k for r in rows) for k in ("upsample", "keep", "remove")}
    info = {"pool": len(pool), "rule": {"up": a.up, "drop": a.drop, "factor": a.factor,
                                        "conflict": "upsample wins over remove"},
            "per_model": {m: sel[m][3] for m in sel}, "actions": counts,
            "training_copies_next_round": len(expanded),
            "inputs": {"pool": sha(Path(a.pool)), "captioner_scores": sha(Path(a.captioner_scores)),
                       **({"generator_scores": sha(Path(a.generator_scores))} if a.generator_scores else {})}}
    (out / "selection_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("pool", "per_model", "actions", "training_copies_next_round")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
