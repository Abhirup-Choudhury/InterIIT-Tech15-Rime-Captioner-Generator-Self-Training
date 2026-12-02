"""reports/<run>.md + .json (main venv): which converter to put in front of the DSP stage.

1. speed: seconds per description (batched; amortised over the batch), model load, peak GPU memory, retries, failures
2. problems: generator_eval's validator problems per converter, by kind, and the claims removed by number-grounding
3. claim accuracy vs gold (conv.compare): recall / precision / wrong / missed / extra, overall and per DSP group
4. end to end: the base_v2 samples rendered with each converter's claims (variants all / safe), scored by the real
   evaluator (its checks come from the gold claims, so this is the true effect), paired against the raw samples on the
   same items; next to the same renders driven by the gold claims (the ceiling). Plus CER, broken audio, the fixed
   natural-speech checks and the naturalness proxy p(rendered beats raw) (0.5 = no difference)."""
import collections
import json
from pathlib import Path

from . import paths
from .common import jsonl, log
from .schema import problem_kind

GROUPS = ["timeline", "pitch", "onset", "loudness", "room", "noise", "channel"]


def build(cfg: dict, run_dir: Path, items: list[str], rendered: dict) -> str:
    """rendered: {name: folder with results/} for every scored render (converter variants and gold references)."""
    from dsp.report import render_stats, subset_metrics
    from ft.compare import paired
    from scoring import report as ev_report
    itemset = set(items)
    base_res = paths.BASE_V2 / "results"
    out = {"items": len(items), "speed": {}, "problems": {}, "accuracy": {}, "end_to_end": {}}
    inputs = {r["id"]: r for r in jsonl(run_dir / "inputs.jsonl")}
    over300 = sum(len(r["description"].split()) > 300 for r in inputs.values())
    for conv in cfg["converters"]:
        rows = jsonl(run_dir / f"claims_{conv}.jsonl")
        if not rows:
            continue
        stf = run_dir / f"claims_{conv}.jsonl.stats.json"
        st = json.loads(stf.read_text()) if stf.exists() else {}
        secs = sorted(r["seconds"] for r in rows)
        out["speed"][conv] = {"descriptions": len(rows), "s_mean": round(sum(secs) / len(secs), 3),
                              "s_median": secs[len(secs) // 2], "s_max": secs[-1], "load_s": st.get("load_s"),
                              "peak_gb": st.get("peak_gb"), "tokens_out_mean": round(sum(r["tokens_out"] for r in rows) / len(rows)),
                              "retried": sum(r["attempts"] > 1 for r in rows),
                              "failed": sum(any(p.startswith("conversion failed") for p in r["problems"]) for r in rows),
                              "oom_splits": st.get("oom_splits"), "final_batch_size": st.get("final_batch_size")}
        out["problems"][conv] = dict(collections.Counter(problem_kind(p) for r in rows for p in r["problems"]).most_common())
    g = run_dir / "grounding.json"
    out["grounding"] = json.loads(g.read_text()) if g.exists() else {}
    c = run_dir / "compare.json"
    out["accuracy"] = json.loads(c.read_text()) if c.exists() else {}
    raw = subset_metrics(base_res, itemset)
    for name, vd in rendered.items():
        res = vd / "results"
        if not (res / "run_report.json").exists():
            continue
        rl = vd / "render_log.jsonl"
        out["end_to_end"][name] = {"overall": paired(base_res, res), "metrics": subset_metrics(res, itemset),
                                   "proxy": ev_report.compare(paths.BASE_V2, vd).get("round_vs_round") or {},
                                   "render": render_stats(rl) if rl.exists() else None}
    (paths.REPORTS).mkdir(exist_ok=True)
    (paths.REPORTS / f"{cfg['run']}.json").write_text(json.dumps(out, indent=1, default=str))

    f2 = lambda x: "-" if x is None else f"{x:.2f}"
    f3 = lambda x: "-" if x is None else f"{x:.3f}"
    ci = lambda v: f"{v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" if v else "-"
    L = [f"# Description -> claims converters ({cfg['run']})\n",
         f"{len(items)} eval_500 items (the Stage A items), descriptions in full ({over300} of them longer than 300 words; "
         f"word cut: {cfg.get('max_words') or 'none'}). Number-grounding before rendering: "
         f"{'on' if cfg.get('ground_numbers', True) else 'off'}.\n",
         "## 1. Speed (seconds per description, batched; Parler needs ~12.4 s per item of 10 samples in the benchmark)\n",
         "| converter | descriptions | s mean | s median | s max | load s | peak GB | tokens out (mean) | retried | failed | OOM splits |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for conv, s in out["speed"].items():
        L.append(f"| {conv} | {s['descriptions']} | {f2(s['s_mean'])} | {f2(s['s_median'])} | {f2(s['s_max'])} | {s['load_s']} | "
                 f"{s['peak_gb']} | {s['tokens_out_mean']} | {s['retried']} | {s['failed']} | {s['oom_splits']} |")
    L += ["", "## 2. Validator problems (generator_eval's to_structured) and number-grounding\n"]
    for conv, p in out["problems"].items():
        gr = out["grounding"].get(conv, {})
        L.append(f"- **{conv}**: {p or 'none'}; number-grounding removed {gr.get('removed', '-')} of {gr.get('dsp_atomics', '-')} "
                 f"DSP claims before rendering")
    L += ["", "## 3. Claim accuracy vs the gold claims (DSP claims only)\n",
          "| converter | gold | converted | recall | precision | wrong | missed | extra | " + " | ".join(f"{g} recall" for g in GROUPS) + " |",
          "|---|---|---|---|---|---|---|---|" + "---|" * len(GROUPS)]
    for conv, a in out["accuracy"].items():
        o = a["overall"]
        L.append(f"| {conv} | {o['gold']} | {o['converted']} | {f3(o['recall'])} | {f3(o['precision'])} | {o['wrong']} | "
                 f"{o['missed']} | {o['extra']} | " + " | ".join(f3(a['by_group'].get(g, {}).get('recall')) for g in GROUPS) + " |")
    L += ["", "## 4. End to end: base_v2 samples rendered, scored (difference = rendered - raw, 95% paired bootstrap)\n",
          "| render | total | relevance | intelligibility | diversity | proxy p | CER | broken | no artefacts | " +
          " | ".join(GROUPS) + " |", "|---|---|---|---|---|---|---|---|---|" + "---|" * len(GROUPS)]
    L.append(f"| raw (no DSP) | - | - | - | - | - | {f3(raw['cer'])} | {f3(raw['broken'])} | {f3(raw['fixed_no_artefacts'])} | "
             + " | ".join(f3(raw["dsp_met"].get(g)) for g in GROUPS) + " |")
    for name, v in out["end_to_end"].items():
        o, m = v["overall"], v["metrics"]
        L.append(f"| {name} | {ci(o.get('total'))} | {ci(o.get('relevance'))} | {ci(o.get('intelligibility'))} | "
                 f"{ci(o.get('diversity'))} | {f3(v['proxy'].get('p_b_beats_a'))} | {f3(m['cer'])} | {f3(m['broken'])} | "
                 f"{f3(m['fixed_no_artefacts'])} | " + " | ".join(f3(m["dsp_met"].get(g)) for g in GROUPS) + " |")
    L += ["", "Reading guide: pick the converter whose renders keep most of the gold render's gain (row gold_<variant>) at a "
              "speed you can afford; the proxy column says whether the render sounds less natural (below 0.5). The DSP "
              "columns are measured by the same code the renderer uses, so they look good by construction: trust the "
              "listening sheet of generator_dsp for naturalness."]
    md = "\n".join(L) + "\n"
    (paths.REPORTS / f"{cfg['run']}.md").write_text(md, encoding="utf-8")
    log(f"report: {paths.REPORTS / (cfg['run'] + '.md')}")
    return md
