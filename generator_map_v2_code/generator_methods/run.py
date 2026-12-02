"""Round-1 training methods for the generator, every one starting from the UNCHANGED base model, compared on one
shared evaluation (100 eval_500 descriptions x 4 samples, raw and with the DSP stage) with the stored base / RAFT runs.

    venv/bin/python generator_methods/run.py --smoke                        # every stage of every method, tiny data
    venv/bin/python generator_methods/run.py                                # configs/methods.json, all methods
    venv/bin/python generator_methods/run.py --only cfg spin                # some methods
    venv/bin/python generator_methods/run.py --only grpo --force grpo:train # redo one stage (and what follows it)
    venv/bin/python generator_methods/run.py --report                       # only the cross-method report

Methods (each in its own folder, with its own README, configs, data, checkpoints, runs, logs and reports):
  parser  generator_parser_stress   how much the rule converter loses on other wording (rewrites in 4 styles)
  cfg     generator_cfg             classifier-free guidance on the description (dropout fine-tune + guided sampling)
  spin    generator_spin            SPIN: real recording = chosen, the base model's own sample = rejected (DPO loss)
  spind   generator_spin_diffusion  SPIN-Diffusion of the flow-matching pitch editor (real latent vs its own output)
  grpo    generator_grpo            GRPO: online RL with group-relative advantages and a KL anchor to base
  parser3 generator_parser3         the rule parser v3 (converter cp3) vs v2: dev, held-out wordings, end-to-end points
  f5      generator_f5              SPRING_F5 flow-matching TTS: zero-shot (phase 0), then description conditioning
                                    with Parler's Flan-T5 + a duration predictor (phase 1)
  f5ref   generator_f5_ref          reference clips for voice variety, no training: SPRING_F5 cloning (step 1) and
                                    the trained description model with a reference per sample (step 2)
  f5ctrl  generator_f5_ctrl         DSP's pauses and pitch inside F5: SDEdit of DSP-edited clips + matched references
                                    (part 1, no training); the control map + consistency loss (part 2, Phase 2)
Stages are resumable: a method's finished stages are recorded in <method folder>/state_<run>.json and skipped.
Logs: <method folder>/logs/<stage>_<run>.log; this runner's own lines go to stdout (run_round1_methods.sh tees them)."""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods import paths                       # noqa: E402
from methods.common import load_json, log, save_json, sh   # noqa: E402

paths.setup()
ORDER = ["parser", "cfg", "spin", "spind", "grpo", "parser3", "f5", "f5ref", "f5ctrl", "r2"]


class Ctx:
    """What a method's pipeline gets: its config, its folder, the shared eval settings, and helpers."""

    def __init__(self, key: str, top: dict, top_path: Path):
        self.key, self.top, self.top_path = key, top, top_path
        self.dir, self.pkg = paths.METHOD_DIRS[key]
        self.cfg_path = (paths.REPO / top["methods"][key]).resolve()
        self.cfg = load_json(self.cfg_path)
        self.name = self.cfg["name"]
        self.run_dir = self.dir / "runs" / self.name
        self.logs = self.dir / "logs"
        self.state_f = self.dir / f"state_{self.name}.json"
        self.state = load_json(self.state_f) if self.state_f.exists() else {"stages": {}, "seconds": {}}
        self.E = top["eval"]

    def save(self):
        save_json(self.state_f, self.state)

    def sh(self, args: list, stage: str, env: dict | None = None, parler: bool = False, cwd: Path | None = None,
           f5: bool = False):
        """python -m <args> in the Parler env (parler=True), the F5 env (f5=True) or the main venv, cwd = the method folder."""
        py = paths.F5_PY if f5 else paths.PY if parler else paths.MAIN_PY
        sh([py] + list(args), self.logs / f"{stage}_{self.name}.log", cwd or self.dir, env)

    # ---- the shared evaluation of the arms a method produced (arms.json -> evals.json)
    def eval_arms(self) -> dict:
        from methods import evalset
        arms = load_json(self.run_dir / "arms.json")
        evals_f = self.run_dir / "evals.json"
        evals = load_json(evals_f) if evals_f.exists() else {}
        E = {**self.E, **self.cfg.get("eval_overrides", {})}
        for a in arms:
            if a["name"] in evals:
                log(f"{self.key}: arm {a['name']} evaluated earlier")
                continue
            log(f"{self.key}: evaluating arm {a['name']} ({a.get('what', '')})")
            t0 = time.time()
            r = evalset.evaluate_arm(a, E, self.run_dir, self.logs / f"eval_{self.name}.log")
            evals[a["name"]] = {**r, "what": a.get("what"), "seconds": round(time.time() - t0)}
            save_json(evals_f, evals)
        return evals

    def probe(self, tag: str, adapter: str, model_dir, env: dict | None = None) -> Path:
        """A val_400 probe run of one model (the method config's "probe" block) -> its results folder."""
        from methods import evalset
        P = self.cfg["probe"]
        return evalset.probe(self.run_dir / f"probe_{tag}", adapter, Path(model_dir) if model_dir else None, env or {}, P,
                             self.logs / f"probe_{self.name}.log")


def run_method(key: str, top: dict, top_path: Path, force: list[str]) -> None:
    ctx = Ctx(key, top, top_path)
    mod = importlib.import_module(f"{ctx.pkg}.pipeline")
    stages = mod.stages(ctx)
    names = [n for n, _ in stages]
    redo = [s.split(":", 1)[1] for s in force if s.startswith(f"{key}:")]
    if key in force:
        redo = names
    for r in redo:
        if r not in names:
            raise SystemExit(f"{key}: no stage {r} (stages: {names})")
    first_redo = min((names.index(r) for r in redo), default=None)
    log(f"===== {key} ({ctx.dir.name}, config {ctx.cfg_path.name}, run {ctx.name}): stages {names}")
    for i, (n, fn) in enumerate(stages):
        if ctx.state["stages"].get(n) == "done" and (first_redo is None or i < first_redo):
            log(f"{key}: {n} done earlier, skipped")
            continue
        log(f"{key}: ----- {n}")
        t0 = time.time()
        res = fn()
        ctx.state["stages"][n] = "done"
        ctx.state["seconds"][n] = round(time.time() - t0)
        if res is not None:
            ctx.state.setdefault("results", {})[n] = res
        ctx.save()
        log(f"{key}: {n} done in {(time.time() - t0) / 60:.1f} min")


def report(top: dict, name: str, keys: list[str]) -> None:
    from methods.report import build
    evals = {}
    for k in keys:
        if k in ("parser", "parser3"):
            continue
        d, _ = paths.METHOD_DIRS[k]
        cfg = load_json((paths.REPO / top["methods"][k]).resolve())
        f = d / "runs" / cfg["name"] / "evals.json"
        if f.exists():
            evals[k] = load_json(f)
    print(build(top, evals, name))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(HERE / "configs" / "methods.json"))
    ap.add_argument("--smoke", action="store_true", help="configs/smoke.json: every stage on tiny data")
    ap.add_argument("--only", nargs="+", choices=ORDER)
    ap.add_argument("--force", nargs="*", default=[], help="<method> or <method>:<stage> to run again (and the stages after it)")
    ap.add_argument("--report", action="store_true", help="only the cross-method report")
    a = ap.parse_args()
    top_path = (HERE / "configs" / "smoke.json") if a.smoke else Path(a.config).resolve()
    top = load_json(top_path)
    keys = [k for k in ORDER if k in top["methods"] and (not a.only or k in a.only)]
    t0 = time.time()
    if not a.report:
        for k in keys:
            tk = time.time()
            run_method(k, top, top_path, a.force)
            log(f"===== {k} finished in {(time.time() - tk) / 60:.1f} min")
    report(top, top["report_name"], keys)
    log(f"all done in {(time.time() - t0) / 60:.1f} min; report: {paths.REPORTS / (top['report_name'] + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
