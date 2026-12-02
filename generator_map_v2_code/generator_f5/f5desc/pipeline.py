"""generator_f5's stages (run by generator_methods/run.py as method "f5"; this module runs in the main venv and
starts the F5-environment modules through ctx.sh(..., f5=True)).

PHASE 0 (no training)
  fetch       SPRING_F5 + Vocos present (downloaded if not); IndicF5 is gated: used only if already downloaded
  refs        the reference pool (clone mode) and seconds per character (no-reference mode) from train_25k
  check       Parler's encoder loads; the zero-initialised model equals SPRING_F5; our sampler equals F5's own;
              the eval texts are covered by F5's vocabulary. A failure stops the method
  zeroshot    the shared evaluation, RAW only (100 eval_500 descriptions x 4): spring-f5-noref, spring-f5-clone
  gate0       pass = CER per language and broken audio no worse than the unchanged Parler on the same items
              (rule in the config, fixed before the run). Phase 1 runs only if an arm passes (or
              phase1_if_gate_fails is true); otherwise every later stage records "skipped: gate"
PHASE 1 (description conditioning)
  prepare     mel cache, F5 character ids, durations, pooled descriptions (train_25k)
  duration    the duration predictor (vs the rules)
  train_xattn cross-attention only, SPRING_F5 frozen
  train_full  everything, from train_xattn's EMA weights
  probe       val_400 probes (never in eval_500): every checkpoint at w_desc 0, the zero-shot no-reference model
              (the same seeds), then the extra description guidance w_desc in pick.w_desc on the best checkpoint
  pick        highest probe total with broken audio at most pick.broken_abs above the zero-shot model's
  eval        the pick on the shared evaluation, raw AND with the DSP stage
  report      reports/<name>.md / .json (the cross-method table is generator_methods' report)"""
import json
from pathlib import Path

from methods.common import load_json, log, save_json, write_jsonl


def stages(ctx):
    cfg, run = ctx.cfg, ctx.run_dir
    from f5desc import paths as FP
    ck = FP.CKPT / cfg["name"]
    refs_file = FP.CACHE / f"refs_{cfg['name']}.json"

    def gate_ok() -> bool:
        g = run / "gate0.json"
        return cfg.get("phase1_if_gate_fails", False) or (g.exists() and load_json(g)["phase1"] == "go")

    def skipped():
        return {"skipped": "phase 0 gate not passed (gate0.json); set phase1_if_gate_fails to run it anyway"}

    def fetch():
        from huggingface_hub import snapshot_download
        got = {}
        for rid, d in (("SPRINGLab/SPRING_F5", FP.SPRING), ("charactr/vocos-mel-24khz", FP.VOCOS)):
            need = (d / "checkpoints" / "model_170000.pt") if d == FP.SPRING else (d / "pytorch_model.bin")
            if not need.exists():
                log(f"f5: downloading {rid}")
                snapshot_download(rid, local_dir=str(d), ignore_patterns=["*.pyc"])
            got[rid] = str(d)
        if not FP.F5_PY.exists():
            raise SystemExit(f"the F5 environment is missing: run  venv/bin/python generator_benchmark/setup_envs.py f5")
        got["IndicF5"] = "present" if (FP.INDICF5 / "model.safetensors").exists() else \
            "not used: ai4bharat/IndicF5 is gated (request access on its Hugging Face page, then download it to generator_f5/models/IndicF5)"
        return got

    def refs():
        ctx.sh(["-m", "f5desc.refs", "--config", ctx.cfg_path], "refs", f5=True)
        r = load_json(refs_file)
        return {"groups": r["group_sizes"], "seconds_per_char": r["seconds_per_char"]}

    def check():
        from methods import evalset
        rows = evalset.rows_of(ctx.E)
        f = run / "eval_texts.jsonl"
        run.mkdir(parents=True, exist_ok=True)
        write_jsonl(f, [{"text": r["text"], "language": r["language"]} for r in rows])
        ctx.sh(["-m", "f5desc.check", "--config", ctx.cfg_path, "--eval-texts", f], "check", f5=True)
        return {k: v.get("ok") for k, v in load_json(run / "check.json").items() if isinstance(v, dict)}

    def zeroshot():
        Z = cfg["zeroshot"]
        env = {"F5_REFS": str(refs_file), "F5_W": Z["w"], "F5_NFE": Z["nfe"], "F5_WEIGHTS": cfg["base_weights"]}
        what = {"noref": "SPRING_F5 zero-shot, no reference audio (the description is not used)",
                "clone": "SPRING_F5 zero-shot cloning a train_25k reference (description: gender only)"}
        arms = [{"name": f"zeroshot_{a}", "adapter": f"spring-f5-{a}", "model_dir": None, "env": env, "with_dsp": False,
                 "what": what[a]} for a in Z["arms"]]
        save_json(run / "arms.json", arms)
        ev = ctx.eval_arms()
        return {k: v.get("seconds") for k, v in ev.items()}

    def gate0():
        from methods import paths as MP
        from methods.compare import Run, summary
        K = int(ctx.E["k"])
        base = Run(MP.COMPARATORS["base"] / "results")
        evals = load_json(run / "evals.json")
        arms = {a: Run(Path(e["raw"]) / "results") for a, e in evals.items() if a.startswith("zeroshot_")}
        ids = sorted(set.intersection(base.ids(), *[r.ids() for r in arms.values()]), key=lambda x: x.encode())
        G = cfg["gate0"]
        sb = summary(base, ids, K)
        out = {"items": len(ids), "k": K, "rule": G, "base": sb, "arms": {}, "pass": []}
        for a, r in arms.items():
            s = summary(r, ids, K)
            why = []
            for lg in ("hi", "ta"):
                if s[f"cer_{lg}"] is not None and s[f"cer_{lg}"] > sb[f"cer_{lg}"] + G["cer_increase_max"]:
                    why.append(f"CER {lg} {sb[f'cer_{lg}']:.3f} -> {s[f'cer_{lg}']:.3f}")
            if s["broken"] is not None and s["broken"] > sb["broken"] + G["broken_increase_max"]:
                why.append(f"broken {sb['broken']:.3f} -> {s['broken']:.3f}")
            out["arms"][a] = {**s, "verdict": "PASS" if not why else "FAIL: " + "; ".join(why)}
            if not why:
                out["pass"].append(a)
        out["phase1"] = "go" if out["pass"] else "blocked"
        save_json(run / "gate0.json", out)
        log(f"f5 gate0: {out['phase1']} ({ {a: v['verdict'] for a, v in out['arms'].items()} })")
        return {"phase1": out["phase1"], "pass": out["pass"]}

    def prepare():
        if not gate_ok():
            return skipped()
        ctx.sh(["-m", "f5desc.data", "--config", ctx.cfg_path], "prepare", f5=True)
        from f5desc.data import out_dir
        return load_json(out_dir(cfg) / "prepare_stats.json")

    def duration():
        if not gate_ok():
            return skipped()
        ctx.sh(["-m", "f5desc.durfit", "--config", ctx.cfg_path], "duration", f5=True)
        return load_json(run / "duration.json")

    def train_xattn():
        if not gate_ok():
            return skipped()
        ctx.sh(["-m", "f5desc.train", "--config", ctx.cfg_path, "--stage", "xattn"], "train_xattn", f5=True)
        return load_json(run / "train_xattn_summary.json")

    def train_full():
        if not gate_ok():
            return skipped()
        if not cfg["train"].get("full"):
            return {"skipped": "no train.full block in the config"}
        ctx.sh(["-m", "f5desc.train", "--config", ctx.cfg_path, "--stage", "full"], "train_full", f5=True)
        return load_json(run / "train_full_summary.json")

    def _env(ckpt: Path, wd: float):
        S = cfg["sample"]
        return {"F5_CKPT": str(ckpt), "F5_DUR": str(ck / "duration.pt"), "F5_W": S["w"], "F5_WD": wd, "F5_NFE": S["nfe"]}

    def _probe_summary(res: Path) -> dict:
        from methods import paths as MP
        from methods.compare import Run, summary
        K = int(cfg["probe"]["k"])
        r, b = Run(res), Run(MP.PROBE_BASE / "results")
        ids = sorted(r.ids() & b.ids(), key=lambda x: x.encode())
        return summary(r, ids, K)

    def probe():
        if not gate_ok():
            return skipped()
        cands = [("xattn", ck / "xattn" / "final")]
        if cfg["train"].get("full"):
            cands += [(f"full_s{s}", ck / "full" / f"s{s}") for s in cfg["train"]["full"].get("save_steps", [])]
            cands.append(("full", ck / "full" / "final"))
        out = {}
        Z = cfg["zeroshot"]
        res = ctx.probe("zeroshot_noref", "spring-f5-noref", None,
                        {"F5_REFS": str(refs_file), "F5_W": Z["w"], "F5_NFE": Z["nfe"], "F5_WEIGHTS": cfg["base_weights"]})
        out["zeroshot_noref"] = {**_probe_summary(res), "ckpt": None, "w_desc": None}
        for tag, d in cands:
            res = ctx.probe(tag, "f5-desc", None, _env(d, 0.0))
            out[tag] = {**_probe_summary(res), "ckpt": str(d), "w_desc": 0.0}
            log(f"f5 probe {tag}: total {out[tag]['total']:.3f}, CER {out[tag]['cer_hi']}/{out[tag]['cer_ta']}")
        best = max(cands, key=lambda c: out[c[0]]["total"])
        for wd in cfg["pick"]["w_desc"]:
            tag = f"{best[0]}_wd{wd:g}"
            res = ctx.probe(tag, "f5-desc", None, _env(best[1], wd))
            out[tag] = {**_probe_summary(res), "ckpt": str(best[1]), "w_desc": wd}
            log(f"f5 probe {tag}: total {out[tag]['total']:.3f}")
        save_json(run / "probes.json", out)
        return {k: round(v["total"], 3) for k, v in out.items()}

    def pick():
        if not gate_ok():
            return skipped()
        P = load_json(run / "probes.json")
        ref = P["zeroshot_noref"]
        ok = {k: v for k, v in P.items() if k != "zeroshot_noref" and v["broken"] <= ref["broken"] + cfg["pick"]["broken_abs"]}
        if not ok:
            raise SystemExit("f5 pick: every checkpoint breaks more audio than the zero-shot model + pick.broken_abs")
        k = max(ok, key=lambda x: ok[x]["total"])
        pk = {"tag": k, "ckpt": ok[k]["ckpt"], "w_desc": ok[k]["w_desc"], "probe_total": ok[k]["total"],
              "zeroshot_probe_total": ref["total"], "candidates": {x: round(v["total"], 3) for x, v in P.items()}}
        save_json(run / "pick.json", pk)
        return pk

    def evaluate():
        if not gate_ok():
            return skipped()
        pk = load_json(run / "pick.json")
        arms = load_json(run / "arms.json")
        if not any(a["name"] == "desc_pick" for a in arms):
            arms.append({"name": "desc_pick", "adapter": "f5-desc", "model_dir": None,
                         "env": _env(Path(pk["ckpt"]), pk["w_desc"]),
                         "what": f"SPRING_F5 + Parler's Flan-T5 cross-attention, {pk['tag']} (w_desc {pk['w_desc']})"})
            save_json(run / "arms.json", arms)
        ev = ctx.eval_arms()
        return {k: v.get("seconds") for k, v in ev.items()}

    def report():
        from f5desc.report import build
        print(build(ctx))

    return [("fetch", fetch), ("refs", refs), ("check", check), ("zeroshot", zeroshot), ("gate0", gate0),
            ("prepare", prepare), ("duration", duration), ("train_xattn", train_xattn), ("train_full", train_full),
            ("probe", probe), ("pick", pick), ("eval", evaluate), ("report", report)]
