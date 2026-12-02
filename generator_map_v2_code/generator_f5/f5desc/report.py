"""reports/<name>.md / .json of generator_f5: phase 0 (zero-shot SPRING_F5 vs the unchanged Parler, the gate) and
phase 1 (data, duration predictor, training, probes, pick, the shared evaluation of the pick). Main venv."""
from pathlib import Path

from methods.common import load_json, save_json


def _f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def build(ctx) -> str:
    cfg, run = ctx.cfg, ctx.run_dir
    out = {}
    L = [f"# generator_f5 ({cfg['name']}): SPRING_F5 flow matching, zero-shot and description-conditioned", ""]
    if (run / "check.json").exists():
        c = load_json(run / "check.json")
        out["check"] = c
        L += ["## Checks", "",
              f"- Parler's description encoder: {c['t5_load']['tensors']} tensors, missing {len(c['t5_load']['missing'])}, unexpected {len(c['t5_load']['unexpected'])}",
              f"- zero-initialised model vs SPRING_F5: max abs difference {c['identity']['max_abs_diff']}",
              f"- our sampler vs SPRING_F5's own (no reference): max abs difference {c['sampler']['max_abs_diff']:.2e}",
              f"- eval texts: {c['vocab']['chars']} characters, {c['vocab']['oov']} missing from F5's vocabulary", ""]
    if (run / "gate0.json").exists():
        g = load_json(run / "gate0.json")
        out["gate0"] = g
        L += [f"## Phase 0: zero-shot, raw output ({g['items']} eval_500 descriptions x {g['k']})", "",
              f"Gate (fixed before the run): CER per language up by at most {g['rule']['cer_increase_max']} and broken "
              f"audio up by at most {g['rule']['broken_increase_max']} vs the unchanged Parler on the same items.", "",
              "| system | total | relevance | intelligibility | diversity | CER hi / ta | broken | voices (all samples) | verdict |",
              "|---|---|---|---|---|---|---|---|---|"]
        rows = [("Parler, unchanged", g["base"], "-")] + [(a, v, v["verdict"]) for a, v in g["arms"].items()]
        for name, s, v in rows:
            L.append(f"| {name} | {_f(s['total'])} | {_f(s['relevance'])} | {_f(s['intelligibility'])} | {_f(s['diversity'])} | "
                     f"{_f(s['cer_hi'])} / {_f(s['cer_ta'])} | {_f(s['broken'])} | {_f(s['voices_all'], 2)} | {v} |")
        L += ["", f"Phase 1: **{g['phase1']}**" + ("" if g["phase1"] == "go" else
              (" (run anyway: phase1_if_gate_fails)" if cfg.get("phase1_if_gate_fails") else "")), ""]
    from f5desc.data import out_dir
    ps = out_dir(cfg) / "prepare_stats.json"
    if ps.exists():
        p = load_json(ps)
        out["prepare"] = p
        L += ["## Phase 1", "", f"- Data: {p['kept']} of {p['listed']} train_25k clips ({p['hours']} h; train {p['splits']['train']}, "
              f"val {p['splits']['val']}); dropped: fewer frames than characters {p['too_few_frames']}, too long {p['too_long']}; "
              f"characters missing from F5's vocabulary {p['oov_chars']} in {p['clips_with_oov']} clips; longest description "
              f"{p['desc_tokens_max']} Flan-T5 tokens (never cut)."]
    if (run / "duration.json").exists():
        d = load_json(run / "duration.json")
        out["duration"] = d
        L.append(f"- Clip length on {d['val']} held-out clips (mean abs error): the stated length {d['rule_stated']['mae_s']:.2f} s "
                 f"({d['stated_length_share']:.0%} of descriptions state it; used when given); the predictor with the length "
                 f"hidden {d['predictor_length_hidden']['mae_s']:.2f} s (used otherwise), vs characters x s/char "
                 f"{d['rule_chars']['mae_s']:.2f} s (Phase 0's rule).")
    for st in ("xattn", "full"):
        f = run / f"train_{st}_summary.json"
        if f.exists():
            s = load_json(f)
            out[f"train_{st}"] = s
            e0, e1 = s["eval_0"], s["eval_final"]
            L.append(f"- Training {st}: {s['steps']} steps in {s['wall_s'] / 3600:.2f} h (peak {s['peak_gb']} GB). Held-out "
                     f"flow loss with / without the description: {e0['val_loss_desc']:.4f} / {e0['val_loss_nodesc']:.4f} at the start, "
                     f"{e1['val_loss_desc']:.4f} / {e1['val_loss_nodesc']:.4f} at the end (description gain {e1['desc_gain']:+.4f}).")
    if (run / "probes.json").exists():
        P = load_json(run / "probes.json")
        out["probes"] = P
        L += ["", f"Probes (val_400, {cfg['probe']['n']} descriptions x {cfg['probe']['k']}, raw):", "",
              "| candidate | total | relevance | intelligibility | diversity | CER hi / ta | broken | voices |", "|---|---|---|---|---|---|---|---|"]
        for k, s in P.items():
            L.append(f"| {k} | {_f(s['total'])} | {_f(s['relevance'])} | {_f(s['intelligibility'])} | {_f(s['diversity'])} | "
                     f"{_f(s['cer_hi'])} / {_f(s['cer_ta'])} | {_f(s['broken'])} | {_f(s['voices_all'], 2)} |")
    if (run / "pick.json").exists():
        pk = load_json(run / "pick.json")
        out["pick"] = pk
        L += ["", f"Pick: **{pk['tag']}** (w_desc {pk['w_desc']}), probe total {pk['probe_total']:.3f} vs zero-shot "
              f"{pk['zeroshot_probe_total']:.3f}. Its shared evaluation (raw and with DSP, against Parler / RAFT) is in "
              f"generator_methods' report."]
    md = "\n".join(L) + "\n"
    rep = ctx.dir / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{cfg['name']}.md").write_text(md, encoding="utf-8")
    save_json(rep / f"{cfg['name']}.json", out)
    return md
