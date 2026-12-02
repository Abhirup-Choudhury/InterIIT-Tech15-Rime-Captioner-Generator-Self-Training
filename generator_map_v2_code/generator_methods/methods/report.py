"""The cross-method report (main venv): every evaluated arm next to the stored base / RAFT-B / RAFT-A runs, raw and
with the DSP stage, on the same descriptions and the same number of samples K.

reports/<run>.md / .json. Per arm: points (total, relevance, intelligibility, diversity), CER per language, broken
audio, counted voices (generous, gated: what the PS counts) and voices among all samples; the paired difference vs
base and vs RAFT-B with 95% intervals; the verdict of the win rule fixed in the config (raw vs base raw, DSP vs
base + DSP). Beating RAFT-B (training on random own samples) is the stronger claim: RAFT-A did not beat it."""
from pathlib import Path

from . import paths
from .common import log, save_json
from .compare import Run, paired, summary, verdict

paths.setup()


def _f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def _d(p):
    return f"{p['delta']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]"


def build(cfg: dict, evals: dict, out_name: str) -> str:
    """evals = {method: {arm: {"raw": dir, "dsp": dir, "what": str}}}."""
    E, K, rule = cfg["eval"], cfg["eval"]["k"], cfg["win_rule"]
    comp = {k: Run(v / "results") for k, v in paths.COMPARATORS.items()}
    arms = {(m, a): {kk: (Run(Path(v) / "results") if kk in ("raw", "dsp") else v) for kk, v in d.items()}
            for m, ad in evals.items() for a, d in ad.items()}
    if not arms:
        return "nothing evaluated yet"
    ids = set.intersection(*[c.ids() for c in comp.values()], *[x["raw"].ids() for x in arms.values()])
    ids = sorted(ids, key=lambda x: x.encode("utf-8"))
    n_expected = int(E["n"]) if str(E["n"]).isdigit() else None
    note = "" if n_expected is None or len(ids) == n_expected else \
        f" (WARNING: {n_expected} items expected, {len(ids)} shared by every run)"
    out = {"items": len(ids), "k": K, "rule": rule, "comparators": {}, "arms": {}}
    for k, r in comp.items():
        out["comparators"][k] = summary(r, ids, K)
    for (m, a), x in arms.items():
        row = {"method": m, "arm": a, "what": x.get("what"), "raw": summary(x["raw"], ids, K)}
        row["raw_vs_base"] = paired(comp["base"], x["raw"], ids, K)
        row["raw_vs_raft_b"] = paired(comp["raft_b"], x["raw"], ids, K)
        row["raw_verdict"] = verdict(row["raw_vs_base"], out["comparators"]["base"], row["raw"], rule)
        if "dsp" in x:
            row["dsp"] = summary(x["dsp"], ids, K)
            row["dsp_vs_base"] = paired(comp["base_dsp"], x["dsp"], ids, K)
            row["dsp_vs_raft_b"] = paired(comp["raft_b_dsp"], x["dsp"], ids, K)
            row["dsp_verdict"] = verdict(row["dsp_vs_base"], out["comparators"]["base_dsp"], row["dsp"], rule)
        out["arms"][f"{m}/{a}"] = row
        log(f"report: {m}/{a} raw total {row['raw']['total']:.3f} (vs base {_d(row['raw_vs_base']['total'])})")
    L = [f"# Round-1 methods vs base and RAFT ({out_name})", "",
         f"{len(ids)} eval_500 descriptions{note}, K = {K} samples each (comparators: their samples 0..{K - 1}), "
         f"profile {E['profile']}. Points = relevance 5 + diversity 2 + intelligibility 1 (naturalness is not scored "
         "here). Intervals: the scorer's paired bootstrap (95%).", "",
         f"Win rule (fixed before the run): total vs base with the 95% interval above {rule['total_lo_above']}, CER up by "
         f"at most {rule['cer_increase_max']} per language, broken audio up by at most {rule['broken_increase_max']}.", ""]
    for kind in ("raw", "dsp"):
        L += [f"## {'Raw model output' if kind == 'raw' else 'With the DSP stage (rule converter v2, PSOLA)'}", "",
              "| system | total | relevance | intelligibility | diversity | CER hi / ta | broken | counted voices | voices (all samples) | vs base | vs RAFT-B | verdict |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        cmap = {"raw": [("base (unchanged)", "base"), ("RAFT-B (random own samples)", "raft_b"), ("RAFT-A", "raft_a")],
                "dsp": [("base + DSP", "base_dsp"), ("RAFT-B + DSP", "raft_b_dsp"), ("RAFT-A + DSP", "raft_a_dsp")]}[kind]
        for label, k in cmap:
            s = out["comparators"][k]
            L.append(f"| {label} | {_f(s['total'])} | {_f(s['relevance'])} | {_f(s['intelligibility'])} | {_f(s['diversity'])} | "
                     f"{_f(s['cer_hi'])} / {_f(s['cer_ta'])} | {_f(s['broken'])} | {_f(s['counted_voices'], 2)} | "
                     f"{_f(s['voices_all'], 2)} | - | - | - |")
        for name, row in out["arms"].items():
            if kind not in row:
                continue
            s = row[kind]
            v, why = row[f"{kind}_verdict"]
            L.append(f"| **{name}** | {_f(s['total'])} | {_f(s['relevance'])} | {_f(s['intelligibility'])} | {_f(s['diversity'])} | "
                     f"{_f(s['cer_hi'])} / {_f(s['cer_ta'])} | {_f(s['broken'])} | {_f(s['counted_voices'], 2)} | "
                     f"{_f(s['voices_all'], 2)} | {_d(row[f'{kind}_vs_base']['total'])} | {_d(row[f'{kind}_vs_raft_b']['total'])} | "
                     f"{v}{': ' + '; '.join(why) if why else ''} |")
        L.append("")
    L += ["## What each arm is", ""] + [f"- **{n}**: {r.get('what') or ''}" for n, r in out["arms"].items()] + [""]
    L += ["Caveat: an unjudged sample's judge checks are estimated from its run's judged siblings (generator_eval's "
          "expected_mets); for the K = 10 comparators those siblings may be samples 4-9.", ""]
    md = "\n".join(L)
    paths.REPORTS.mkdir(parents=True, exist_ok=True)
    (paths.REPORTS / f"{out_name}.md").write_text(md, encoding="utf-8")
    save_json(paths.REPORTS / f"{out_name}.json", out)
    return md
