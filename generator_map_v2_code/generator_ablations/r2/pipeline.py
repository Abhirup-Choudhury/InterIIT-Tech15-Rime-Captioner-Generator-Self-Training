"""generator_ablations stages for generator_methods' runner (main venv). One config = one JOB (cfg["job"]); the four night jobs
run in parallel, each with its own config, state file, run folder and GPU (run_ablations.sh):

  sweep    no training: sampler options on the v2 breath-map model (guidance interval, APG, CFG-Zero*, matched
           references), probed on val_400; the best (pause texture inside the real range) -> the shared eval
  grow     test A1: GROW-RL (r2.grow.train) from v2 -> probes of its checkpoints -> the best -> the shared eval
  supb     test B: references in training (f5ctrl.train + r2.refbatch, warm start from v2, + the teammate's loss
           changes and the audit's oversampling) -> probes with / without references -> the shared eval
  growffn  test C: Grow-FFN (f5desc.growffn, G-Freeze) retrained from SPRING_F5: description stage (full, from
           f5_v1's xattn stage) -> map stages a + b (v2 recipe + the same loss changes) -> probes -> the shared eval
Every eval and probe uses the "nojudge" profile (the judge needs ~29 GB; generator_ablations/r2/report.py ranks on the measured
checks + CER, which nojudge scores exactly like dev). Shared eval = 100 eval_500 x 4 (raw + DSP "safe" groups) plus
100 x 10 raw for the voice count."""
import json
import os
from pathlib import Path

from methods.common import load_json, log, save_json

from . import paths

REPO = paths.REPO
F5CK = REPO / "generator_f5" / "checkpoints" / "f5_v1"
V2 = REPO / "generator_f5_ctrl" / "checkpoints" / "ctrl_v2" / "b" / "final"
V1 = REPO / "generator_f5_ctrl" / "checkpoints" / "ctrl_v1" / "b" / "s1500"
REFS = REPO / "generator_f5" / "data" / "refs_f5_v1.json"
MATCH = REPO / "generator_f5_ctrl" / "data" / "ctrl_v1" / "pool_pitch.json"
TEXTURE = (-55.0, -35.0)        # pause level window a candidate must sit in (real speech -37..-51 dB; v1 -65..-81)


def ctrl_env(ckpt, **kw) -> dict:
    """The v2 model's shipped sampling (map in the unconditional branch, rescale 0.7) + options."""
    e = {"F5_CTRL_CKPT": str(ckpt), "F5_DUR": str(F5CK / "duration.pt"), "F5_W": 2.0, "F5_NFE": 32, "F5_WMAP": 0.0,
         "F5_UNCOND_MAP": 1, "F5_RESCALE": 0.7}
    e.update({k: v for k, v in kw.items() if v is not None})
    return e


def refs_env() -> dict:
    return {"F5_CTRL_REFS": 1, "F5_REFS": str(REFS), "F5_REF_MATCH": str(MATCH)}


def stages(ctx):
    cfg, run = ctx.cfg, ctx.run_dir
    job = cfg["job"]
    from methods import evalset
    from .report import summary, table

    def probe(tag, env) -> dict:
        res = ctx.probe(tag, "f5-ctrl", None, {**env, "F5_COUNTS": str(run / f"counts_{tag}.jsonl")})
        s = summary(res, K=int(cfg["probe"]["k"]))
        log(f"r2 {job} probe {tag}: night {s['night_total']:.3f} measured {s['measured_points']:.3f} pitch "
            f"{s.get('share_pitch')} cer {s['cer_hi']:.3f}/{s['cer_ta']:.3f} voices {s['voices_all']:.2f} pause "
            f"{s.get('pause_level_db')} dB")
        return {"env": env, "results": str(res), **s}

    def texture_ok(s) -> bool:
        p = s.get("pause_level_db")
        return p is None or TEXTURE[0] <= p <= TEXTURE[1]

    def probes_file():
        return run / "probes.json"

    def add_probe(tag, env):
        P = load_json(probes_file()) if probes_file().exists() else {}
        if tag not in P:
            P[tag] = probe(tag, env)
            save_json(probes_file(), P)
        return P[tag]

    def eval_arms(names_envs: list[tuple[str, dict, str]]):
        """[(arm name, env, what)] -> the shared eval (100 x 4 raw + DSP safe) and 100 x 10 raw for voices."""
        arms = load_json(run / "arms.json") if (run / "arms.json").exists() else []
        have = {a["name"] for a in arms}
        for n, env, what in names_envs:
            if n not in have:
                arms.append({"name": n, "adapter": "f5-ctrl", "model_dir": None,
                             "env": {**env, "F5_COUNTS": str(run / f"counts_eval_{n}.jsonl")}, "what": what})
        save_json(run / "arms.json", arms)
        ev = ctx.eval_arms()
        E10 = {**ctx.E, "k": 10}
        for n, env, what in names_envs:
            d = run / f"div10_{n}"
            if not (d / "f5-ctrl" / "results" / "run_report.json").exists():
                evalset.generate(d, "f5-ctrl", None, {**env, "F5_COUNTS": str(run / f"counts_div10_{n}.jsonl")}, E10,
                                 ctx.logs / f"div10_{ctx.name}.log")
            ev[n]["div10"] = str(d / "f5-ctrl")
        save_json(run / "evals.json", ev)
        return ev

    def report_stage():
        ev = load_json(run / "evals.json") if (run / "evals.json").exists() else {}
        rows = {}
        for n, e in ev.items():
            rows[f"{n} raw"] = summary(Path(e["raw"]) / "results", K=4)
            if e.get("dsp"):
                rows[f"{n} + rec DSP"] = summary(Path(e["dsp"]) / "results", K=4)
            if e.get("div10"):
                d = summary(Path(e["div10"]) / "results", K=10, texture=False)
                rows[f"{n} raw, K=10"] = {k: d[k] for k in ("voices_counted", "voices_counted_single", "voices_all",
                                                             "diversity_points_measured", "night_total")}
        P = load_json(probes_file()) if probes_file().exists() else {}
        md = [f"# generator_ablations {job} ({cfg['name']})", "", cfg.get("what", ""), "",
              "Night ranking: measured checks (DSP + ASR) x 5 + intelligibility + diversity from measured-gated voices "
              "(r2/report.py). The judge is off (nojudge); compare with the baselines in reports/night.md.", ""]
        if P:
            md += ["## Probes (30 val_400 x 4)", "", table(P), ""]
        if rows:
            md += ["## Shared eval (100 eval_500)", "", table(rows), ""]
        out = paths.REPORTS / f"{cfg['name']}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(md))
        save_json(paths.REPORTS / f"{cfg['name']}.json", {"probes": P, "eval": rows})
        print("\n".join(md))

    # ------------------------------------------------------------------ sweep
    def sweep_probe():
        out = {}
        out["S0"] = add_probe("S0", ctrl_env(V2))
        for t_lo in cfg["sweep"]["gi_t_lo"]:
            out[f"GI{t_lo}"] = add_probe(f"GI{t_lo}", ctrl_env(V2, F5_GI=f"{t_lo},{cfg['sweep']['gi_w_lo']}"))
        out["APG"] = add_probe("APG", ctrl_env(V2, F5_APG=cfg["sweep"]["apg_eta"]))
        out["CFGZ"] = add_probe("CFGZ", ctrl_env(V2, F5_CFGZ=cfg["sweep"]["cfgz_steps"]))
        out["R0"] = add_probe("R0", {**ctrl_env(V2), **refs_env()})
        best = max([k for k in out if k not in ("S0", "R0") and texture_ok(out[k])] or ["S0"],
                   key=lambda k: out[k]["night_total"])
        if best != "S0":
            out["R_best"] = add_probe("R_best", {**out[best]["env"], **refs_env()})
        out["V1"] = add_probe("V1", ctrl_env(V1, F5_WMAP=1.0, F5_UNCOND_MAP=0, F5_RESCALE=0.7))
        return {k: round(v["night_total"], 3) for k, v in out.items()}

    def sweep_eval():
        P = load_json(probes_file())
        cand = [k for k in P if k != "V1" and texture_ok(P[k])]
        top = sorted(cand, key=lambda k: -P[k]["night_total"])[: int(cfg["sweep"]["finalists"])]
        if "S0" not in top:
            top.append("S0")
        save_json(run / "finalists.json", top)
        ev = eval_arms([(f"sw_{k}", P[k]["env"], f"v2 map model, sampler {k}") for k in top])
        return {k: v.get("seconds") for k, v in ev.items()}

    # ------------------------------------------------------------------ grow (test A1)
    def grow_train():
        ctx.sh(["-m", "r2.grow.train", "--config", str(paths.ROOT / cfg["grow_config"])] + cfg.get("grow_args", []),
               "grow_train", f5=True, cwd=paths.ROOT)
        return load_json(paths.RUNS / gname() / "summary.json")

    def gname():
        return load_json(paths.ROOT / cfg["grow_config"])["name"] + ("_smoke" if "--smoke" in cfg.get("grow_args", []) else "")

    def ckpts_of(root: Path, tags):
        return [(t, root / t) for t in tags if (root / t / "meta.json").exists()]

    def grow_probe():
        root = paths.CKPT / gname()
        tags = sorted((p.name for p in root.glob("s*") if (p / "meta.json").exists()), key=lambda s: int(s[1:]))
        pick = [t for t in tags if int(t[1:]) % int(cfg["probe_every"]) == 0] or tags[-1:]
        if tags and tags[-1] not in pick:
            pick.append(tags[-1])
        out = {"V2": add_probe("V2", ctrl_env(V2))}
        for t in pick:
            out[t] = add_probe(f"grow_{t}", ctrl_env(root / t))
        return {k: round(v["night_total"], 3) for k, v in out.items()}

    def pick_and_eval(prefix: str, base_tag: str):
        P = load_json(probes_file())
        base = P[base_tag]
        ok = {k: v for k, v in P.items() if k.startswith(prefix) and texture_ok(v)
              and v["cer_hi"] <= base["cer_hi"] + 0.01 and v["cer_ta"] <= base["cer_ta"] + 0.01
              and (v["broken"] or 0) <= (base["broken"] or 0) + 0.01}
        if not ok and cfg.get("smoke_force_pick"):           # smoke only: exercise the eval path anyway
            ok = {k: v for k, v in P.items() if k.startswith(prefix)}
        if not ok:
            save_json(run / "pick.json", {"pick": None, "reason": "no checkpoint passed the CER / broken / texture guards"})
            return {"pick": None}
        best = max(ok, key=lambda k: ok[k]["night_total"])
        save_json(run / "pick.json", {"pick": best, "env": P[best]["env"], "night_total": P[best]["night_total"],
                                      "base_night_total": base["night_total"]})
        ev = eval_arms([(f"{cfg['name']}_{best}", P[best]["env"], f"{job}: {best}")])
        return {"pick": best, **{k: v.get("seconds") for k, v in ev.items()}}

    # ------------------------------------------------------------------ f5ctrl-trained tests (B, C)
    def link_ctrl_data(name: str):
        """f5ctrl.train reads data/<name>, runs/<name>/maps.json and checkpoints/<name>/pitchnet.pt: the v2 ones."""
        C = paths.CTRL
        for src, dst in ((C / "data" / "ctrl_v2", C / "data" / name),
                         (C / "checkpoints" / "ctrl_v2" / "pitchnet.pt", C / "checkpoints" / name / "pitchnet.pt")):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                os.symlink(src, dst)
        mj = C / "runs" / name / "maps.json"
        mj.parent.mkdir(parents=True, exist_ok=True)
        if not mj.exists():
            mj.write_text((C / "runs" / "ctrl_v2" / "maps.json").read_text())

    def ctrl_cfg_path(key: str) -> Path:
        return paths.ROOT / cfg[key]

    def train_ctrl(key: str, stage: str):
        cp = ctrl_cfg_path(key)
        link_ctrl_data(load_json(cp)["name"])
        ctx.sh(["-m", "f5ctrl.train", "--config", str(cp), "--stage", stage], f"train_{stage}", f5=True, cwd=paths.CTRL)
        return {"config": str(cp)}

    def probe_ctrl_ckpts(key: str, with_refs: bool):
        name = load_json(ctrl_cfg_path(key))["name"]
        root = paths.CTRL / "checkpoints" / name / "b"
        out = {"V2": add_probe("V2", ctrl_env(V2))}
        for t, d in ckpts_of(root, cfg["probe_ckpts"]):
            out[f"{job}_{t}"] = add_probe(f"{job}_{t}", ctrl_env(d))
            if with_refs:
                out[f"{job}_{t}_refs"] = add_probe(f"{job}_{t}_refs", {**ctrl_env(d), **refs_env()})
        if with_refs:
            out["V2_refs"] = add_probe("V2_refs", {**ctrl_env(V2), **refs_env()})
        return {k: round(v["night_total"], 3) for k, v in out.items()}

    # ------------------------------------------------------------------ growffn (test C)
    def growffn_blocks():
        out = run / "blocks.json"
        if not out.exists():
            ctx.sh(["-m", "r2.select_blocks", "--n", str(cfg["grow_blocks"]), "--out", str(out)], "growffn_blocks",
                   f5=True, cwd=paths.ROOT)
        return load_json(out)["blocks"]

    def growffn_desc():
        fc = load_json(paths.ROOT / cfg["f5_config"])
        blocks = load_json(run / "blocks.json")["blocks"]
        fc["grow_ffn"] = {"blocks": blocks, "mode": "freeze"}
        cp = paths.ROOT / "configs" / f"_{fc['name']}.generated.json"
        cp.write_text(json.dumps(fc, indent=1))
        F = paths.F5
        for src, dst in ((F / "data" / "f5_v1", F / "data" / fc["name"]),
                         (F / "checkpoints" / "f5_v1" / "xattn", F / "checkpoints" / fc["name"] / "xattn")):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                os.symlink(src, dst)
        ctx.sh(["-m", "f5desc.train", "--config", str(cp), "--stage", "full"], "growffn_desc", f5=True, cwd=F)
        return {"config": str(cp), "blocks": blocks}

    S = {
        "sweep": [("sweep_probe", sweep_probe), ("sweep_eval", sweep_eval), ("report", report_stage)],
        "grow": [("grow_train", grow_train), ("grow_probe", grow_probe),
                 ("eval", lambda: pick_and_eval("grow_", "V2")), ("report", report_stage)],
        "supb": [("pairs", lambda: (paths.DATA / "pairs.json").exists() or ctx.sh(["-m", "r2.pairs"], "pairs", cwd=paths.ROOT)),
                 ("train_b", lambda: train_ctrl("ctrl_config", "b")),
                 ("probe", lambda: probe_ctrl_ckpts("ctrl_config", True)),
                 ("eval", lambda: pick_and_eval("supb_", "V2")), ("report", report_stage)],
        "growffn": [("blocks", growffn_blocks), ("desc_full", growffn_desc),
                    ("train_a", lambda: train_ctrl("ctrl_config", "a")), ("train_b", lambda: train_ctrl("ctrl_config", "b")),
                    ("probe", lambda: probe_ctrl_ckpts("ctrl_config", False)),
                    ("eval", lambda: pick_and_eval("growffn_", "V2")), ("report", report_stage)],
    }
    return S[job]
