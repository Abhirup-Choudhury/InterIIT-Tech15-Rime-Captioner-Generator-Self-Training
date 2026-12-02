"""reports/<name>.md / .json (main venv): part 1 (SDEdit, matched references) and part 2 (the control map + consistency
loss) next to the systems they must beat, on the same items. Points come from the shared summary
(generator_methods.compare); "timing" / "pitch" = the share of the scorer's MEASURED timing / pitch checks met (the
groups the DSP timeline and pitch steps target); voice similarity = mean ECAPA cosine between an item's samples."""
from pathlib import Path

from methods.common import load_json, save_json


def _f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def _d(p):
    return f"{p['delta']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]"


COLS = ("| system | total | relevance | intelligibility | diversity | CER hi / ta | broken | timing | pitch | "
        "voices (all) | voice similarity |")
SEP = "|---|---|---|---|---|---|---|---|---|---|---|"


def _row(label, s):
    return (f"| {label} | {_f(s['total'])} | {_f(s['relevance'])} | {_f(s['intelligibility'])} | {_f(s['diversity'])} | "
            f"{_f(s['cer_hi'])} / {_f(s['cer_ta'])} | {_f(s['broken'])} | {_f(s.get('share_timing'))} | "
            f"{_f(s.get('share_pitch'))} | {_f(s.get('voices_all'), 2)} | {_f(s.get('pair_cos'))} |")


def build(ctx) -> str:
    from methods import paths as MP
    from methods.compare import Run, paired, summary
    from f5ref.stats import counts, voice_stats
    from f5ctrl import paths as CP
    from f5ctrl.stats import group_shares
    CP.setup()
    from f5desc import paths as FP
    cfg, run = ctx.cfg, ctx.run_dir
    out = {"name": cfg["name"]}
    L = [f"# generator_f5_ctrl ({cfg['name']}): DSP's pauses and pitch inside F5 (SDEdit; the control map)", ""]
    cj = CP.RUNS / cfg["name"] / "check.json"
    if cj.exists():
        c = load_json(cj)
        out["check"] = c
        L += ["## Checks", ""] + [f"- {k}: {'ok' if v.get('ok') else 'FAILED'} "
                                  f"({ {kk: vv for kk, vv in v.items() if kk != 'ok' and not isinstance(vv, dict)} })"
                                  for k, v in c.items() if isinstance(v, dict)] + [""]

    def table(probes: dict, ref_key: str, title: str, K: int):
        nonlocal L
        rr = {k: Run(Path(v["results"])) for k, v in probes.items()}
        ids = sorted(set.intersection(*[r.ids() for r in rr.values()]), key=lambda x: x.encode())
        L += [f"## {title} ({len(ids)} {cfg['probe']['set']} items x {K})", "", COLS, SEP]
        for k, v in probes.items():
            L.append(_row(f"**{k}**" if k != ref_key else f"{k} (comparison)", v) + "")
        L += ["", f"Paired difference vs {ref_key} (95% interval, total / relevance / intelligibility):", ""]
        for k in probes:
            if k == ref_key:
                continue
            p = paired(rr[ref_key], rr[k], ids, K)
            L.append(f"- {k}: {_d(p['total'])} / {_d(p['relevance'])} / {_d(p['intelligibility'])}")
        L += ["", *[f"- {k}: {v['what']}" for k, v in probes.items() if v.get("what")], ""]

    K = int(cfg["probe"]["k"])
    if (run / "probes_part1.json").exists():
        p1 = load_json(run / "probes_part1.json")
        out["part1"] = p1
        table(p1, "f5_dsp_all", "Part 1: SDEdit and matched references (no training), probe", K)
    if (CP.RUNS / cfg["name"] / "maps.json").exists():
        m = load_json(CP.RUNS / cfg["name"] / "maps.json")
        out["maps"] = m
        L += ["## Part 2: the control map", "",
              f"- training maps: {m['rows_for_training']} clips ({m['failed']} failed); share of clips whose description "
              f"states each group, before -> after the check against the audio: "
              + ", ".join(f"{g} {v['stated']} -> {v['kept_after_verification']}" for g, v in m["share_of_clips_with_each_group"].items()),
              f"- verification counts: {m['verification_counts']}"]
    pj = CP.RUNS / cfg["name"] / "pitchnet.json"
    if pj.exists():
        L.append(f"- pitch reader (consistency loss): {load_json(pj)}")
    for st in ("a", "b"):
        f = CP.RUNS / cfg["name"] / f"train_{st}_summary.json"
        if f.exists():
            s = load_json(f)
            e0, e1 = s["eval_0"], s["eval_final"]
            L.append(f"- train {st}: {s['steps']} steps in {s['wall_s'] / 3600:.2f} h (peak {s['peak_gb']} GB); held-out flow "
                     f"loss with / without the map {e0['val_flow_map']:.4f} / {e0['val_flow_nomap']:.4f} -> "
                     f"{e1['val_flow_map']:.4f} / {e1['val_flow_nomap']:.4f} (map gain {e1['map_gain']:+.4f})"
                     + (f"; consistency error with / without the map {e1['val_cons_map']:.4f} / {e1['val_cons_nomap']:.4f}"
                        if "val_cons_map" in e1 else ""))
            out[f"train_{st}"] = s
    L.append("")
    if (run / "probes_part2.json").exists():
        p2 = load_json(run / "probes_part2.json")
        p1 = load_json(run / "probes_part1.json") if (run / "probes_part1.json").exists() else {}
        both = {k: p1[k] for k in ("f5_raw", "f5_dsp_all") if k in p1} | p2
        out["part2"] = p2
        table(both, "f5_dsp_all" if "f5_dsp_all" in both else next(iter(both)), "Part 2 probes", K)
    if (run / "pick.json").exists():
        L += [f"Picks: {load_json(run / 'pick.json')}", ""]
    ev = load_json(run / "evals.json") if (run / "evals.json").exists() else {}
    if ev:
        f5ev = load_json(FP.RUNS / cfg["f5_run"] / "evals.json")
        Ke = int(ctx.E["k"])
        L += [f"## Shared evaluation (eval_500, K = {Ke}); the new arms' DSP = recording groups only", ""]
        for kind in ("raw", "dsp"):
            sys_ = {"RAFT-A" + (" + full DSP" if kind == "dsp" else ""): MP.COMPARATORS["raft_a" if kind == "raw" else "raft_a_dsp"] / "results",
                    "trained F5" + (" + full DSP" if kind == "dsp" else ""): Path(f5ev["desc_pick"][kind]) / "results"}
            for lab, d in cfg.get("compare_evals", {}).items():           # e.g. the version-1 map model
                dd = CP.REPO / d[kind] if isinstance(d, dict) and kind in d else None
                if dd is not None and (dd / "results" / "run_report.json").exists():
                    sys_[lab + (" + recording DSP" if kind == "dsp" else "")] = dd / "results"
            for a, e in ev.items():
                if kind in e:
                    sys_[a + (" + recording DSP" if kind == "dsp" else "")] = Path(e[kind]) / "results"
            rr = {k: Run(p) for k, p in sys_.items()}
            ids = sorted(set.intersection(*[r.ids() for r in rr.values()]), key=lambda x: x.encode())
            L += [f"### {'Raw' if kind == 'raw' else 'After DSP'} ({len(ids)} items)", "", COLS, SEP]
            refk = list(sys_)[1]
            for k, r in rr.items():
                s = {**summary(r, ids, Ke), **voice_stats(r, ids, Ke), **group_shares(sys_[k], ids, Ke)}
                out.setdefault("eval", {})[f"{kind}:{k}"] = s
                L.append(_row(k, s))
            L.append("")
            for k in list(sys_)[2:]:
                p = paired(rr[refk], rr[k], ids, Ke)
                L.append(f"- {k} minus {refk}: total {_d(p['total'])}, relevance {_d(p['relevance'])}, "
                         f"intelligibility {_d(p['intelligibility'])}")
            L.append("")
            if kind == "raw":                                       # what fills the pauses (real speech: -37..-51 dB,
                from f5ctrl.stats import pause_texture              # breath-like share 0.09-0.30, onset rise 29-40 dB)
                L += ["Pause texture (pauses >= 0.25 s; level re loud speech / breath-like share / onset rise in 30 ms; "
                      "real speech -37..-51 dB / 0.09-0.30 / 29-40):", "", "| system | pause dB | breath | onset dB |", "|---|---|---|---|"]
                for k, pth in sys_.items():
                    pt = pause_texture(pth, Ke)
                    out.setdefault("pause_texture", {})[k] = pt
                    L.append(f"| {k} | {pt.get('pause_level_db')} | {pt.get('breath_share')} | {pt.get('onset_rise_db')} |")
                L.append("")
    if (run / "sampling.json").exists():
        sj = load_json(run / "sampling.json")
        out["sampling"] = sj
        L += ["## Sampling settings against guidance over-shoot (probe; pause texture: level re loud speech / breath-like "
              "share / onset rise in 30 ms; real speech -37..-51 dB / 0.09-0.30 / 29-40)", "",
              "| setting | total | + recording DSP | CER hi / ta | pause dB | breath | onset |", "|---|---|---|---|---|---|---|"]
        for k, v in sj.items():
            if isinstance(v, dict):
                L.append(f"| {k} | {_f(v.get('total'))} | {_f(v.get('post_total'))} | {_f(v.get('cer_hi'))} / {_f(v.get('cer_ta'))} | "
                         f"{v.get('pause_level_db')} | {v.get('breath_share')} | {v.get('onset_rise_db')} |")
        L += ["", f"Chosen for the shared evaluation: {sj.get('chosen')}", ""]
    cn = {f.stem.replace("counts_", ""): counts(f) for f in sorted(run.glob("counts_*.jsonl"))}
    if cn:
        L += ["## Adapter counts", ""] + [f"- {k}: {v}" for k, v in cn.items()] + [""]
        out["counts"] = cn
    md = "\n".join(L)
    CP.REPORTS.mkdir(parents=True, exist_ok=True)
    (CP.REPORTS / f"{cfg['name']}.md").write_text(md, encoding="utf-8")
    save_json(CP.REPORTS / f"{cfg['name']}.json", out)
    return md
