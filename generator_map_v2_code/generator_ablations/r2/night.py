"""generator_ablations/reports/night.md (main venv): every night candidate next to the stored baselines, on what the judge-free
profile measures exactly (measured checks + CER + measured-gated voices; r2/report.py), plus the guards of the win
rule against the v2 model + recording DSP (the starting point):
  CER up <= 0.01 per language, broken up <= 0.01, pause level inside the real range, voices (K = 10) not below.
Points vs v2 are measured points + intelligibility + diversity; the human listening veto comes after (listening set
generator_naturalness/listening/r2_final, built by `python -m r2.night --listening`).
    venv/bin/python -m r2.night [--smoke] [--listening]"""
import argparse
import json
from pathlib import Path

from . import paths
from .report import summary, table

B = {  # stored runs (100 shared eval_500 items, K = 4, scored with dev: their measured rows are the same rows)
    "v2 map (start) + rec DSP": "generator_f5_ctrl/runs/ctrl_v2/eval_ctrl_pick/dsp/results",
    "v2 map (start), raw": "generator_f5_ctrl/runs/ctrl_v2/eval_ctrl_pick/f5-ctrl/results",
    "v1 map samp-fix + rec DSP (4.810)": "generator_f5_ctrl/runs/ctrl_v1/eval_ctrl_sampling/dsp/results",
    "F5 + full DSP": "generator_f5/runs/f5_v1/eval_desc_pick/dsp/results",
    "RAFT-A + full DSP (submission)": "generator_raft_dsp/runs/raft_dsp_v2/baseline_RAFT-full-A/results",
}
JOBS = ["sweep", "grow", "supb", "growffn"]


def listening(cand: dict, smoke: bool) -> None:
    """generator_naturalness/listening/r2_final: the real clip, v2 + rec DSP (the start), v1 samp-fix + rec DSP and every
    night candidate + rec DSP; 12 pages whose description asks for pauses (the naturalness veto)."""
    import subprocess
    ex_f = paths.REPO / "generator_naturalness" / "extra_sets.json"
    ex = json.loads(ex_f.read_text()) if ex_f.exists() else {"systems": {}, "sets": {}}
    names = []
    for n, s in cand.items():
        key = "r2_" + n.split("] ")[1].split(" + ")[0].replace(" ", "_")
        ex["systems"][key] = [str(Path(s["_dir"]).relative_to(paths.REPO)), f"generator_ablations night: {n} ({s.get('what')})",
                              None]
        names.append(key)
    ex["sets"]["r2_final"] = {"title": "generator_ablations night: every candidate vs the v2 start, v1 and the real clip",
                              "all": ["real", "map_v2+recdsp", "map_samp+recdsp"] + names, "pages": 12, "repeats": 1,
                              "ref": "map_v2+recdsp",
                              "only": {"rule": "the full DSP placed a pause in F5's render of this sample",
                                       "logs": ["generator_f5/runs/f5_v1/eval_desc_pick/dsp/render_log.jsonl"]},
                              "core": ["real", "map_v2+recdsp"] + names}
    ex_f.write_text(json.dumps(ex, indent=1))
    if not smoke:
        subprocess.run([str(paths.MAIN_PY), str(paths.REPO / "generator_naturalness" / "listen.py"), "build", "--sets",
                        "r2_final"], cwd=str(paths.REPO), check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--listening", action="store_true")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    ids = [r["clip_id"] for r in pq.read_table(paths.REPO / B["v2 map (start) + rec DSP"] / "items.parquet",
                                               columns=["clip_id"]).to_pylist()]
    rows = {n: summary(paths.REPO / p, ids, K=4) for n, p in B.items()}
    base = rows["v2 map (start) + rec DSP"]
    cand = {}
    for j in JOBS:
        cfg = json.loads((paths.ROOT / "configs" / f"{'smoke_' if a.smoke else ''}job_{j}.json").read_text())
        f = paths.RUNS / cfg["name"] / "evals.json"
        if not f.exists():
            continue
        for n, e in json.loads(f.read_text()).items():
            if e.get("dsp"):
                s = summary(Path(e["dsp"]) / "results", None if a.smoke else ids, K=4)
                if e.get("div10"):
                    d = summary(Path(e["div10"]) / "results", None if a.smoke else ids, K=10, texture=False)
                    s["voices_counted_K10"], s["voices_all_K10"] = d["voices_counted"], d["voices_all"]
                    s["diversity_points_K10"] = d["diversity_points_measured"]
                s["what"] = e.get("what")
                s["_dir"] = e["dsp"]
                cand[f"[{j}] {n} + rec DSP"] = s
    lines = ["# generator_ablations: the night's candidates vs the stored baselines", "",
             "100 shared eval_500 items, K = 4 (+ K = 10 for voices). Judge off: measured checks (DSP + ASR) x 5 + "
             "intelligibility + diversity from measured-gated voices. Real speech: measured share 0.965 (DSP) on the "
             "same items (generator_analysis/reports/loss_breakdown.md).", "", "## Baselines", "", table(rows), "",
             "## Candidates", "", table(cand) if cand else "(none evaluated yet)", ""]
    if cand:
        lines += ["## Guards vs the starting point (v2 + rec DSP)", "", "| candidate | night total vs v2 | CER hi | CER ta | "
                  "broken | pause dB in real range | verdict (before listening) |", "|---|---|---|---|---|---|---|"]
        for n, s in cand.items():
            ok_cer = s["cer_hi"] <= base["cer_hi"] + 0.01 and s["cer_ta"] <= base["cer_ta"] + 0.01
            ok_br = (s["broken"] or 0) <= (base["broken"] or 0) + 0.01
            p = s.get("pause_level_db")
            ok_p = p is None or -55 <= p <= -35
            d = s["night_total"] - base["night_total"]
            v = "candidate" if (ok_cer and ok_br and ok_p and d > 0) else "no"
            lines.append(f"| {n} | {d:+.3f} | {s['cer_hi']:.3f} | {s['cer_ta']:.3f} | {s['broken']:.3f} | "
                         f"{p} ({'ok' if ok_p else 'OUT'}) | {v} |")
        lines += ["", "Intervals: run `generator_methods` paired bootstraps on the finalists after the night (dev profile, "
                  "judge on) - the guards above are point estimates.", ""]
    if a.listening and cand:
        listening(cand, a.smoke)
    out = paths.REPORTS / ("night_smoke.md" if a.smoke else "night.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    (out.with_suffix(".json")).write_text(json.dumps({"baselines": rows, "candidates": cand}, indent=1, default=str))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
