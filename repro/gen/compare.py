#!/usr/bin/env python3
"""OUT/eval_info.json (written by evaluate_generators.py) -> OUT/comparison.{md,json} + OUT/per_item.csv.

Headline per generator = generator_eval's own points (run_report.json): relevance 5 x share (pooled over all checks),
speaker diversity 2 x mean distinct-speaker count / 10, intelligibility 1 - CER (IndicConformer); total out of 8
(naturalness is diagnostic only in this evaluator). Per-item totals (for the paired comparison): 5 x mean share_est of
the item's samples + 2 x the item's distinct-speaker count / 10 + max(0, 1 - the item's mean CER). Paired bootstrap
(10,000 resamples of the items, seed 9786) of each generator minus the first. DSP edits: samples where the DSP stage
kept at least one edit, and kept edits per group (from dsp/render_log.jsonl).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path


def per_item(results: Path) -> dict[str, dict]:
    import pandas as pd
    items = pd.read_parquet(results / "items.parquet")
    samples = pd.read_parquet(results / "samples.parquet")
    out = {}
    for _, it in items.iterrows():
        s = samples[(samples.clip_id == it.clip_id) & samples.rejected.isna()]
        shares = [x for x in s.share_est.tolist() if x is not None and x == x]
        rel = 5 * statistics.fmean(shares) if shares else 0.0
        div_d = it.diversity
        cnt = div_d["0.8"]["count_complete"] if isinstance(div_d, dict) and div_d.get("0.8") else 0
        cer = it.cer_mean if it.cer_mean == it.cer_mean and it.cer_mean is not None else 1.0
        intel = max(0.0, 1 - cer)
        out[it.clip_id] = {"relevance": rel, "diversity": 2 * cnt / 10, "intelligibility": intel,
                           "cer": cer, "total": rel + 2 * cnt / 10 + intel,
                           "rejected": int(samples[(samples.clip_id == it.clip_id)].rejected.notna().sum())}
    return out


def dsp_edits(dsp_dir: Path) -> dict:
    f = dsp_dir / "render_log.jsonl"
    if not f.is_file():
        return {}
    n, edited, groups = 0, 0, {}
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        n += 1
        kept = [g for g, act in r.get("actions", {}).items() if act.get("fixed") and not act.get("reverted")]
        edited += bool(kept)
        for g in kept:
            groups[g] = groups.get(g, 0) + 1
    return {"samples": n, "samples_edited": edited, "kept_edits_by_group": groups}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    info = json.loads((out / "eval_info.json").read_text())
    names = list(info["generators"])
    rows, items = [], {}
    for n in names:
        res = Path(info["generators"][n]["results"])
        rep = json.loads((res / "run_report.json").read_text())
        p, h = rep["points"], rep["headline"]
        total = sum(p[k] for k in ("relevance", "diversity", "intelligibility") if p.get(k) is not None)
        items[n] = per_item(res)
        rows.append({"generator": n, "path": info["generators"][n]["path"],
                     "weights_sha256": info["generators"][n]["weights_sha256"], "status": rep["status"],
                     "relevance_5": p["relevance"], "diversity_2": p["diversity"], "intelligibility_1": p["intelligibility"],
                     "total_8": total, "relevance_share": h.get("relevance_est"), "cer": h.get("cer_mean"),
                     "speakers_per_10": h.get("diversity_count_complete_0.8"), "rejected": rep.get("rejected_count"),
                     "judge_usd": rep.get("llm_usage", {}).get("spent_usd"), "judge_calls": rep.get("llm_usage", {}).get("calls"),
                     "dsp": dsp_edits(res.parent) if res.parent.name == "dsp" else {}})
    ref = names[0]
    paired = []
    for n in names[1:]:
        common = sorted(set(items[ref]) & set(items[n]))
        res = {}
        for key in ("total", "relevance", "diversity", "intelligibility"):
            diffs = [items[n][c][key] - items[ref][c][key] for c in common]
            rng = random.Random(9786)
            boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(10000))
            res[key] = {"mean": statistics.fmean(diffs), "ci95": [boots[249], boots[9749]],
                        "wins": sum(d > 1e-9 for d in diffs), "losses": sum(d < -1e-9 for d in diffs)}
        paired.append({"a": n, "b": ref, "n": len(common), **res})
    (out / "comparison.json").write_text(json.dumps({"info": info, "systems": rows, "paired": paired}, indent=1))
    with open(out / "per_item.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id"] + [f"{n}_{k}" for n in names for k in ("total", "relevance", "diversity", "intelligibility", "cer")])
        for c in sorted(items[ref]):
            w.writerow([c] + [round(items[n].get(c, {}).get(k, float("nan")), 4) for n in names
                              for k in ("total", "relevance", "diversity", "intelligibility", "cer")])
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"   # noqa: E731
    L = [f"# Generator evaluation: {', '.join(names)}", "",
         f"{info['n_items']} items (`{Path(info['items']).name}`, sha256 `{info['items_sha256'][:16]}`), k = {info['k']} "
         f"samples per item, profile `{info['profile']}`, scored after the `{info['scored']}` stage. generator_eval points: "
         f"relevance /5, speaker diversity /2, intelligibility /1 (1 - CER, IndicConformer); naturalness not scored.", "",
         "| generator | total /8 | relevance /5 | diversity /2 | intelligibility /1 | relevance share | CER | speakers /10 | samples DSP-edited | judge $ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r["dsp"]
        de = f"{d['samples_edited']}/{d['samples']}" if d else "-"
        L.append(f"| {r['generator']} | **{f3(r['total_8'])}** | {f3(r['relevance_5'])} | {f3(r['diversity_2'])} | "
                 f"{f3(r['intelligibility_1'])} | {f3(r['relevance_share'])} | {f3(r['cer'])} | {f3(r['speakers_per_10'])} | "
                 f"{de} | {r['judge_usd'] if r['judge_usd'] is not None else 0:.4f} |")
    if paired:
        L += ["", f"## Paired per-item differences vs {ref} (95% bootstrap CI over items)", "",
              "| A - B | total | relevance | diversity | intelligibility | wins / losses (total) |", "|---|---|---|---|---|---|"]
        for p in paired:
            cell = lambda k: f"{p[k]['mean']:+.3f} [{p[k]['ci95'][0]:+.3f}, {p[k]['ci95'][1]:+.3f}]"   # noqa: E731
            L.append(f"| {p['a']} - {p['b']} | {cell('total')} | {cell('relevance')} | {cell('diversity')} | "
                     f"{cell('intelligibility')} | {p['total']['wins']} / {p['total']['losses']} |")
    L += ["", "Weights: " + "; ".join(f"{r['generator']} = `{r['path']}` (ema.pt sha256 `{r['weights_sha256'][:16]}`)"
                                       for r in rows), ""]
    (out / "comparison.md").write_text("\n".join(L), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
