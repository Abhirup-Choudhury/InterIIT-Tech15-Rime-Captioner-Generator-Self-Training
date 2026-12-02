"""Rank every scored data point by its captioner score and upsample the lowest ones for the next training round.

    python select/select_upsample.py --facts RESULTS/fact_results_<model>_default.jsonl --captions CAPTIONS.jsonl
                                     --out OUT [--clips TRUTH_INPUT/clips.jsonl]

Inputs
  --facts     rubric v3 `scripts.export_facts` output: one `clip` row per scored data point (+ fact / claim rows)
  --captions  the captioner's captions.jsonl: every data point that should have been scored (to report missing ones)
  --clips     optional: rubric clips.jsonl, for the language of each data point

Outputs in OUT
  scores_sorted.csv          every scored data point, highest captioner score first, with its rank and repeat count
  next_round_manifest.csv    clip_id, repeat   (repeat = UPSAMPLE_FACTOR for the upsampled ones, 1 otherwise)
  next_round_expanded.txt    one clip_id per training copy (upsampled clip_ids appear UPSAMPLE_FACTOR times)
  not_scored.csv             data points in captions.jsonl without a score (captioner failed / not converted)
  selection_info.json        counts, threshold score, per-language counts, settings, config hashes

Rules: select/select_config.py (UPSAMPLE_FRACTION, UPSAMPLE_FACTOR, UPSAMPLE_COUNT; env vars override).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import select_config as SC  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--facts", required=True)
    ap.add_argument("--captions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    header, clip_rows, n_facts = {}, {}, collections.Counter()
    for r in read_jsonl(a.facts):
        if "_header" in r:
            header = r["_header"]
        elif r.get("kind") == "clip":
            clip_rows[r["clip_id"]] = r
        elif r.get("kind") == "fact":
            n_facts[r["clip_id"]] += 1
    if not clip_rows:
        raise SystemExit(f"no `clip` rows in {a.facts}: is it the export_facts output?")
    lang = {}
    if a.clips:
        for c in read_jsonl(a.clips):
            lang[c["clip_id"]] = c.get("language") or (c.get("metadata") or {}).get("language")

    expected = []
    for r in read_jsonl(a.captions):
        expected.append({"clip_id": r["clip_id"], "status": r.get("status", "ok"),
                         "has_description": bool((r.get("description") or "").strip())})
    not_scored = [e for e in expected if e["clip_id"] not in clip_rows]

    rows = []
    for cid, r in clip_rows.items():
        raw = r.get(SC.SCORE_FIELD)
        if raw is None:
            not_scored.append({"clip_id": cid, "status": "no score field", "has_description": True})
            continue
        rows.append({"clip_id": cid, "language": lang.get(cid, ""),
                     "captioner_score": round(float(raw) * SC.SCORE_SCALE, 4),
                     "reported_score": round(float(r.get("score", 0.0)) * SC.SCORE_SCALE, 4),
                     "numerator": r.get("numerator"), "denominator": r.get("denominator"),
                     "n_facts": n_facts.get(cid, 0), "n_claims": r.get("n_claims")})

    # lowest first for the cut (ties -> clip_id), then present highest first
    asc = sorted(rows, key=lambda x: (x["captioner_score"], x["clip_id"]))
    n = len(asc)
    n_up = SC.UPSAMPLE_COUNT if SC.UPSAMPLE_COUNT > 0 else math.ceil(SC.UPSAMPLE_FRACTION * n)
    n_up = min(n_up, n)
    up = {x["clip_id"] for x in asc[:n_up]}
    threshold = asc[n_up - 1]["captioner_score"] if n_up else None
    desc = list(reversed(asc))
    for rank, x in enumerate(desc, 1):
        x["rank"] = rank
        x["upsampled"] = int(x["clip_id"] in up)
        x["repeat"] = SC.UPSAMPLE_FACTOR if x["clip_id"] in up else 1

    cols = ["rank", "clip_id", "language", "captioner_score", "reported_score", "numerator", "denominator", "n_facts",
            "n_claims", "upsampled", "repeat"]
    with open(out / "scores_sorted.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(desc)
    with open(out / "next_round_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "repeat"])
        for x in sorted(desc, key=lambda x: x["clip_id"]):
            w.writerow([x["clip_id"], x["repeat"]])
    with open(out / "next_round_expanded.txt", "w", encoding="utf-8") as f:
        for x in sorted(desc, key=lambda x: x["clip_id"]):
            f.write((x["clip_id"] + "\n") * x["repeat"])
    with open(out / "not_scored.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "status", "has_description"])
        w.writeheader()
        w.writerows(not_scored)

    scores = [x["captioner_score"] for x in asc]
    per_lang = collections.Counter(x["language"] or "unknown" for x in desc)
    per_lang_up = collections.Counter(x["language"] or "unknown" for x in desc if x["upsampled"])
    info = {"stage": "select_upsample", "version": SC.VERSION, "config_hash": SC.config_hash(),
            "settings": SC.config_dict(), "rubric": header,
            "data_points_in_captions": len(expected), "scored": n, "not_scored": len(not_scored),
            "upsampled": n_up, "threshold_score": threshold,
            "training_copies_next_round": sum(x["repeat"] for x in desc),
            "score_summary": {"min": scores[0] if scores else None, "median": scores[n // 2] if scores else None,
                              "max": scores[-1] if scores else None,
                              "mean": round(sum(scores) / n, 4) if n else None},
            "per_language": {k: {"scored": v, "upsampled": per_lang_up.get(k, 0)} for k, v in per_lang.items()}}
    (out / "selection_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("scored", "not_scored", "upsampled", "threshold_score",
                                           "training_copies_next_round", "per_language", "config_hash")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
