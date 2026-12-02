"""generator_f5_ctrl's stages (run by generator_methods/run.py as method "f5ctrl"; main venv; the F5-environment parts
through ctx.sh(..., f5=True)). One run, in order:

PART 1: no training (val_400 probe items, probe.n x probe.k)
  check         SDEdit / map model / maps / consistency loss correct; one REAL-size stage-b step fits in GPU memory
  templates     the probe items' raw samples: generator_f5's trained model (its stored no-reference probe) and RAFT-A
                (generated here: the submission's generator, raw); DSP renders of both: all groups (default caps),
                all groups with pauses only at existing gaps (F5), and the SDEdit templates = only the timeline and
                pitch groups (the edits SDEdit should keep); the comparison arms are scored
  pool          the reference pool's measured pitch (the scorer's measure) for references matched to the description
  probe_sdedit  SDEdit of each template at each sdedit.t0 (F5 templates) / sdedit.raft_t0 (RAFT templates), then the
                DSP recording groups ("safe": onset, loudness, room, noise, channel); the trained model with references
                matched to the described pitch (raw); everything scored -> probes_part1.json
PART 2: Phase 2, the control map + consistency loss
  maps          the training maps from each clip's own description, checked against its audio; pitch tracks
  pitchnet      the small pitch reader the consistency loss uses
  train_a       map layers only (the description model frozen)
  train_b       the whole model, flow loss + consistency loss
  probe_ctrl    each checkpoint with the map (w_map 0), then the map guidance values on the best; the best + the DSP
                recording groups -> probes_part2.json
  pick          the best part-2 candidate (raw probe total; broken audio at most pick.broken_abs above generator_f5's)
                and the best part-1 SDEdit arm (probe total after the recording groups)
  eval          both picks on the shared evaluation (raw, then the DSP recording groups only: eval_overrides)
  report        reports/<name>.md / .json
Version 2 configs (ctrl_v2: map version 2, warm start from v1) have no part 1 ("sdedit" block absent: templates, pool
and probe_sdedit are skipped), reuse v1's pitch reader (pitchnet_from), have no stage a (train.init_ctrl) and sample
with the guidance remedies (sample.uncond_map, sample.rescale) everywhere.
  sampling      (added 30 Nov, after listening: the map model's pauses are dead silent and its onsets abrupt, -81 dB vs
                -37..-51 dB in real speech, from guidance over-shoot) the picked checkpoint under sampling.variants
                (keep the map in the unconditional branch, guidance rescale): probes raw + recording groups, pause
                texture; the best variant whose probe total is within sampling.total_tol of the pick's goes to the
                shared evaluation (arm ctrl_sampling) -> sampling.json; the report is rebuilt"""
import json
from pathlib import Path

from methods.common import load_json, log, save_json, write_jsonl

TMPL_GROUPS = ["timeline", "pitch"]                                       # what SDEdit should keep
POST_GROUPS = ["onset", "loudness", "room", "noise", "channel"]           # applied after SDEdit / the map model


def stages(ctx):
    cfg, run = ctx.cfg, ctx.run_dir
    from f5ctrl import paths as CP
    CP.setup()
    from f5desc import paths as FP
    P = cfg["probe"]
    f5_runs = FP.RUNS / cfg["f5_run"]
    f5_ck = FP.CKPT / cfg["f5_run"]
    refs_file = FP.CACHE / f"refs_{cfg['f5_run']}.json"
    ck = CP.CKPT / cfg["name"]

    # ---------------------------------------------------------------- helpers
    def probe_rows():
        from rdsp import system as S
        return S.bench_rows(P["set"], P["n"])

    def atoms_of(rows):
        from rdsp import system as S
        C = ctx.E["claims"]
        from methods import paths as MP
        cl = S.claims_for(rows, C["converter"], (MP.REPO / C["claims_config"]).resolve(), f"claims_{cfg['name']}.log")
        return S.atomics(rows, cl, C.get("ground_numbers", True))

    def render(src: Path, dst: Path, rows, K: int, groups, caps_name: str, score: bool) -> Path:
        from conv.dsp_io import caps, evaluate_dir, render_dir
        at, gr = atoms_of(rows)
        texts = {r["id"]: r["text"] for r in rows}
        ids = [r["id"] for r in rows]
        st = render_dir(src, dst, [(i, j) for i in ids for j in range(K)], at, texts, groups, caps(caps_name),
                        int(ctx.E.get("cpu_workers", 48)), dst.name)
        (dst / "render_stats.json").write_text(json.dumps({**st, "groups": groups, "caps": caps_name, "grounding": gr,
                                                           "source": str(src)}, indent=1, default=str))
        if score:
            evaluate_dir(dst, ids, P["profile"], f"f5ctrl:{cfg['name']}:{dst.name}", ctx.logs / f"score_{cfg['name']}.log")
        return dst

    def generate(tag: str, adapter: str, env: dict, model_dir=None) -> Path:
        from methods import evalset
        E = {"set": P["set"], "n": P["n"], "k": P["k"], "profile": P["profile"]}
        return evalset.generate(run / f"probe_{tag}", adapter, Path(model_dir) if model_dir else None, env, E,
                                ctx.logs / f"probe_{cfg['name']}.log", stage="generate")

    def f5_env(**kw):
        S = cfg["sample"]
        return {"F5_CKPT": str(f5_ck / cfg["f5_ckpt_tag"]), "F5_DUR": str(f5_ck / "duration.pt"), "F5_W": S["w"],
                "F5_NFE": S["nfe"], "F5_REFS": str(refs_file), **kw}

    def summ(res: Path, ids=None) -> dict:
        from methods.compare import Run, summary
        from f5ref.stats import voice_stats
        from f5ctrl.stats import group_shares
        r = Run(res)
        ids = sorted(r.ids() if ids is None else ids, key=lambda x: x.encode())
        K = int(P["k"])
        return {**summary(r, ids, K), **voice_stats(r, ids, K), **group_shares(res, ids, K)}

    # ---------------------------------------------------------------- part 1
    def check():
        from methods import evalset
        rows = evalset.rows_of(ctx.E)[:20]
        f = run / "check_descriptions.jsonl"
        run.mkdir(parents=True, exist_ok=True)
        write_jsonl(f, [{"description": r["description"]} for r in rows])
        ctx.sh(["-m", "f5ctrl.check", "--config", ctx.cfg_path, "--descriptions", f], "check", f5=True)
        c = load_json(CP.RUNS / cfg["name"] / "check.json")
        return {k: v.get("ok") for k, v in c.items() if isinstance(v, dict)} | {"vram_gb": c["vram_stage_b"]["peak_gb"]}

    def templates():
        if "sdedit" not in cfg:
            return {"skipped": "no part 1 in this config"}
        rows = probe_rows()
        K = int(P["k"])
        f5_raw = f5_runs / cfg["f5_probe_dir"] / "f5-desc"                # generator_f5's probe of the same checkpoint
        if not (f5_raw / "results" / "run_report.json").exists():
            raise SystemExit(f"generator_f5's probe of the trained model is missing: {f5_raw}")
        from methods import evalset
        Pe = {"set": P["set"], "n": P["n"], "k": P["k"], "profile": P["profile"]}
        raft_raw = evalset.generate(run / "probe_raft_a", "indic-parler-tts-ft", CP.RAFT_A_MERGED, {}, Pe,
                                    ctx.logs / f"probe_{cfg['name']}.log")
        T = {"f5_raw": str(f5_raw), "raft_raw": str(raft_raw)}
        T["f5_dsp_all"] = str(render(f5_raw, run / "probe_f5_dsp_all", rows, K, TMPL_GROUPS + POST_GROUPS, "default", True))
        T["f5_dsp_existing"] = str(render(f5_raw, run / "probe_f5_dsp_existing", rows, K, TMPL_GROUPS + POST_GROUPS, "existing_pauses", True))
        T["raft_dsp_all"] = str(render(raft_raw, run / "probe_raft_dsp_all", rows, K, TMPL_GROUPS + POST_GROUPS, "default", True))
        T["f5_tmpl"] = str(render(f5_raw, run / "tmpl_f5", rows, K, TMPL_GROUPS, "default", False))
        T["raft_tmpl"] = str(render(raft_raw, run / "tmpl_raft", rows, K, TMPL_GROUPS, "default", False))
        save_json(run / "templates.json", T)
        return {k: Path(v).name for k, v in T.items()}

    def pool():
        if "sdedit" not in cfg:
            return {"skipped": "no part 1 in this config"}
        out = CP.data_dir(cfg) / "pool_pitch.json"
        ctx.sh(["-m", "f5ctrl.pool", "--refs", refs_file, "--out", out], "pool")
        p = load_json(out)
        return {"clips": len(p)}

    def probe_sdedit():
        if "sdedit" not in cfg:
            return {"skipped": "no part 1 in this config"}
        rows = probe_rows()
        K = int(P["k"])
        T = load_json(run / "templates.json")
        arms = {}
        for src, t0s in (("f5", cfg["sdedit"]["t0"]), ("raft", cfg["sdedit"]["raft_t0"])):
            for t0 in t0s:
                tag = f"sdedit_{src}_t{t0:g}"
                raw = generate(tag, "f5-sdedit", f5_env(F5_TEMPLATES=T[f"{src}_tmpl"], F5_T0=t0,
                                                         F5_COUNTS=str(run / f"counts_{tag}.jsonl")))
                post = render(raw, run / f"probe_{tag}" / "post", rows, K, POST_GROUPS, "default", True)
                arms[tag] = {"results": str(post / "results"), "what": f"SDEdit of the {src.upper()} template at t0 {t0:g} "
                                                                      f"+ DSP recording groups", "t0": t0, "template": src}
        res = ctx.probe("matched_ref", "f5-desc-ref", None,
                        f5_env(F5_REF_MATCH=str(CP.data_dir(cfg) / "pool_pitch.json"), F5_WD=0.0,
                               F5_COUNTS=str(run / "counts_matched_ref.jsonl")))
        arms["matched_ref"] = {"results": str(res), "what": "trained model + a real reference matched to the described pitch (raw)"}
        base = {"f5_raw": ("generator_f5's trained model, raw", Path(T["f5_raw"]) / "results"),
                "f5_dsp_all": ("trained F5 + full DSP", Path(T["f5_dsp_all"]) / "results"),
                "f5_dsp_existing": ("trained F5 + DSP, pauses only at existing gaps", Path(T["f5_dsp_existing"]) / "results"),
                "raft_raw": ("RAFT-A, raw", Path(T["raft_raw"]) / "results"),
                "raft_dsp_all": ("RAFT-A + full DSP", Path(T["raft_dsp_all"]) / "results")}
        from methods.compare import Run
        allres = {k: Path(v[1]) for k, v in base.items()} | {k: Path(v["results"]) for k, v in arms.items()}
        ids = set.intersection(*[Run(p).ids() for p in allres.values()])
        out = {}
        for k, p in allres.items():
            out[k] = {"what": base[k][0] if k in base else arms[k]["what"], "results": str(p), **summ(p, ids),
                      **({"t0": arms[k]["t0"], "template": arms[k]["template"]} if k in arms and "t0" in arms[k] else {})}
            log(f"f5ctrl part 1 {k}: total {out[k]['total']:.3f}, timing {out[k].get('share_timing')}, "
                f"pitch {out[k].get('share_pitch')}, voices {out[k]['voices_all']}")
        save_json(run / "probes_part1.json", out)
        return {k: round(v["total"], 3) for k, v in out.items()}

    # ---------------------------------------------------------------- part 2
    def maps_stage():
        ctx.sh(["-m", "f5ctrl.prepare", "--config", ctx.cfg_path], "maps")
        m = load_json(CP.RUNS / cfg["name"] / "maps.json")
        return {"rows": m["rows_for_training"], "failed": m["failed"], "coverage": m["share_of_clips_with_each_group"]}

    def pitchnet():
        if cfg.get("pitchnet_from"):                         # reuse an earlier run's pitch reader (same data, same task)
            import shutil
            src = CP.CKPT / cfg["pitchnet_from"] / "pitchnet.pt"
            (ck).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, ck / "pitchnet.pt")
            shutil.copyfile(CP.RUNS / cfg["pitchnet_from"] / "pitchnet.json", CP.RUNS / cfg["name"] / "pitchnet.json")
            return {"copied_from": str(src), **load_json(CP.RUNS / cfg["name"] / "pitchnet.json")}
        ctx.sh(["-m", "f5ctrl.pitchnet", "--config", ctx.cfg_path], "pitchnet", f5=True)
        return load_json(CP.RUNS / cfg["name"] / "pitchnet.json")

    def train_a():
        if "a" not in cfg["train"]:
            return {"skipped": f"no stage a: stage b starts from {cfg['train'].get('init_ctrl')}"}
        ctx.sh(["-m", "f5ctrl.train", "--config", ctx.cfg_path, "--stage", "a"], "train_a", f5=True)
        return load_json(CP.RUNS / cfg["name"] / "train_a_summary.json")

    def train_b():
        ctx.sh(["-m", "f5ctrl.train", "--config", ctx.cfg_path, "--stage", "b"], "train_b", f5=True)
        return load_json(CP.RUNS / cfg["name"] / "train_b_summary.json")

    def ctrl_env(ckpt: Path, w_map: float, tag: str):
        S = cfg["sample"]
        return {"F5_CTRL_CKPT": str(ckpt), "F5_DUR": str(f5_ck / "duration.pt"), "F5_W": S["w"], "F5_NFE": S["nfe"],
                "F5_WMAP": w_map, "F5_COUNTS": str(run / f"counts_{tag}.jsonl"),
                "F5_UNCOND_MAP": int(bool(S.get("uncond_map", False))), "F5_RESCALE": S.get("rescale", 0.0)}

    def probe_ctrl():
        rows = probe_rows()
        K = int(P["k"])
        cands = ([("a", ck / "a" / "final")] if "a" in cfg["train"] else []) \
            + [(f"b_s{s}", ck / "b" / f"s{s}") for s in cfg["train"]["b"].get("save_steps", [])] + [("b", ck / "b" / "final")]
        out = {}
        for tag, d in cands:
            res = ctx.probe(f"ctrl_{tag}", "f5-ctrl", None, ctrl_env(d, 0.0, f"ctrl_{tag}"))
            out[f"ctrl_{tag}"] = {"ckpt": str(d), "w_map": 0.0, "results": str(res), **summ(res)}
            log(f"f5ctrl probe ctrl_{tag}: total {out[f'ctrl_{tag}']['total']:.3f}")
        best = max(cands, key=lambda c: out[f"ctrl_{c[0]}"]["total"])
        for wm in cfg["w_map"]:
            tag = f"ctrl_{best[0]}_wm{wm:g}"
            res = ctx.probe(tag, "f5-ctrl", None, ctrl_env(best[1], wm, tag))
            out[tag] = {"ckpt": str(best[1]), "w_map": wm, "results": str(res), **summ(res)}
            log(f"f5ctrl probe {tag}: total {out[tag]['total']:.3f}")
        top = max(out, key=lambda k: out[k]["total"])
        post = render(Path(out[top]["results"]).parent, run / f"probe_{top}" / "post", rows, K, POST_GROUPS, "default", True)
        out[f"{top}+post"] = {"ckpt": out[top]["ckpt"], "w_map": out[top]["w_map"], "results": str(post / "results"),
                              **summ(post / "results")}
        save_json(run / "probes_part2.json", out)
        return {k: round(v["total"], 3) for k, v in out.items()}

    def pick():
        p2 = load_json(run / "probes_part2.json")
        p1 = load_json(run / "probes_part1.json") if (run / "probes_part1.json").exists() else {}
        ref = p1.get("f5_raw") or summ(f5_runs / cfg["f5_probe_dir"] / "f5-desc" / "results")
        lim = cfg["pick"]["broken_abs"]
        c2 = {k: v for k, v in p2.items() if not k.endswith("+post") and v["broken"] <= ref["broken"] + lim}
        if not c2:
            raise SystemExit(f"f5ctrl pick: every map checkpoint breaks more audio than generator_f5's model + {lim}")
        k2 = max(c2, key=lambda k: c2[k]["total"])
        sd = {k: v for k, v in p1.items() if k.startswith("sdedit_")}
        pk = {"ctrl": {"tag": k2, "ckpt": c2[k2]["ckpt"], "w_map": c2[k2]["w_map"], "probe_total": c2[k2]["total"]}}
        if sd:
            k1 = max(sd, key=lambda k: sd[k]["total"])
            pk["sdedit"] = {"tag": k1, "t0": sd[k1]["t0"], "template": sd[k1]["template"], "probe_total": sd[k1]["total"]}
        save_json(run / "pick.json", pk)
        return pk

    def evaluate():
        from methods import evalset
        pk = load_json(run / "pick.json")
        rows = evalset.rows_of(ctx.E)
        K = int(ctx.E["k"])
        tdir = tm = None
        if "sdedit" in pk:
            src = {"f5": f5_runs / cfg["f5_eval_dir"] / "f5-desc"}
            tm = pk["sdedit"]["template"]
            if tm == "raft":
                from methods import paths as MP
                src["raft"] = MP.COMPARATORS["raft_a"]
            tdir = render(src[tm], run / f"eval_templates_{tm}", rows, K, TMPL_GROUPS, "default", False)
        arms = load_json(run / "arms.json") if (run / "arms.json").exists() else []
        names = {a["name"] for a in arms}
        if "ctrl_pick" not in names:
            arms.append({"name": "ctrl_pick", "adapter": "f5-ctrl", "model_dir": None,
                         "env": ctrl_env(Path(pk["ctrl"]["ckpt"]), pk["ctrl"]["w_map"], "eval_ctrl_pick"),
                         "what": f"map model {pk['ctrl']['tag']} (w_map {pk['ctrl']['w_map']}); DSP = recording groups only"})
        if "sdedit_pick" not in names and tdir is not None:
            arms.append({"name": "sdedit_pick", "adapter": "f5-sdedit", "model_dir": None,
                         "env": f5_env(F5_TEMPLATES=str(tdir), F5_T0=pk["sdedit"]["t0"], F5_COUNTS=str(run / "counts_eval_sdedit.jsonl")),
                         "what": f"SDEdit of the {tm.upper()} timeline+pitch template at t0 {pk['sdedit']['t0']}; DSP = recording groups only"})
        save_json(run / "arms.json", arms)
        ev = ctx.eval_arms()
        return {k: v.get("seconds") for k, v in ev.items()}

    def report():
        from f5ctrl.report import build
        print(build(ctx))

    def sampling():
        from f5ctrl.stats import pause_texture
        Sm = cfg.get("sampling")
        if not Sm:
            return {"skipped": "no sampling block in the config"}
        rows = probe_rows()
        K = int(P["k"])
        pk = load_json(run / "pick.json")["ctrl"]
        p2 = load_json(run / "probes_part2.json")
        out = {"pick": {"tag": pk["tag"], **{k: p2[pk["tag"]][k] for k in ("total", "relevance", "intelligibility", "cer_hi", "cer_ta", "broken")},
                        **pause_texture(Path(p2[pk["tag"]]["results"]), K)}}
        for v in Sm["variants"]:
            tag = f"samp_{v['tag']}"
            env = {**ctrl_env(Path(pk["ckpt"]), v.get("w_map", 0.0), tag), "F5_UNCOND_MAP": int(bool(v.get("uncond_map"))),
                   "F5_RESCALE": v.get("rescale", 0.0)}
            res = ctx.probe(tag, "f5-ctrl", None, env)
            post = render(res.parent, run / f"probe_{tag}" / "post", rows, K, POST_GROUPS, "default", True)
            out[tag] = {**v, "env": env, "results": str(res), **summ(res), **pause_texture(res, K),
                        "post_total": summ(post / "results")["total"]}
            log(f"f5ctrl sampling {tag}: total {out[tag]['total']:.3f} (pick {out['pick']['total']:.3f}), pause "
                f"{out[tag].get('pause_level_db')} dB, breath {out[tag].get('breath_share')}, onset {out[tag].get('onset_rise_db')}")
        ok = {k: v for k, v in out.items() if k != "pick" and v["total"] >= out["pick"]["total"] - float(Sm["total_tol"])}
        best = max(ok, key=lambda k: ok[k].get("pause_level_db") or -999) if ok else None
        out["chosen"] = best
        save_json(run / "sampling.json", out)
        if best:
            arms = load_json(run / "arms.json")
            if not any(a["name"] == "ctrl_sampling" for a in arms):
                arms.append({"name": "ctrl_sampling", "adapter": "f5-ctrl", "model_dir": None, "env": {**out[best]["env"],
                             "F5_COUNTS": str(run / "counts_eval_ctrl_sampling.jsonl")},
                             "what": f"map model {pk['tag']}, sampling {best} (guidance over-shoot remedies); DSP = recording groups only"})
                save_json(run / "arms.json", arms)
            ctx.eval_arms()
        from f5ctrl.report import build
        build(ctx)
        return {"chosen": best, **{k: (round(v["total"], 3), v.get("pause_level_db")) for k, v in out.items() if isinstance(v, dict)}}

    return [("check", check), ("templates", templates), ("pool", pool), ("probe_sdedit", probe_sdedit),
            ("maps", maps_stage), ("pitchnet", pitchnet), ("train_a", train_a), ("train_b", train_b),
            ("probe_ctrl", probe_ctrl), ("pick", pick), ("eval", evaluate), ("report", report), ("sampling", sampling)]
