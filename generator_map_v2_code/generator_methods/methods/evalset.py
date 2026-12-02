"""The shared evaluation of every method's model (main venv).

  generate  K samples per description on a benchmark set with any generator_benchmark adapter (a merged checkpoint
            through FT_MODEL_DIR, extra environment such as CFG_SCALE), scored raw by generator_eval with the given
            profile -> <run_dir>/<adapter>/ (+ results/). Resumable: the benchmark skips finished samples and scores.
  dsp       the same samples through the DSP stage driven by the rule converter's claims (the cached claims, the
            converter and the number grounding RAFT-A + DSP was scored with: rdsp.system), then scored
  probe     a small generate on val_400 (never in eval_500) for picking a strength / scale
Every number comes from generator_eval; nothing is re-implemented here."""
import os
import subprocess
from pathlib import Path

from . import paths
from .common import log

paths.setup()


def generate(run_dir: Path, adapter: str, model_dir: Path | None, env_extra: dict, E: dict, log_file: Path,
             stage: str = "both") -> Path:
    """run_benchmark.py into run_dir (an absolute --run-name), one adapter. Returns run_dir/<adapter>."""
    env = dict(os.environ, **{k: str(v) for k, v in (env_extra or {}).items()})
    if model_dir is not None:
        env["FT_MODEL_DIR"] = str(model_dir)
    cmd = [str(paths.MAIN_PY), str(paths.BENCH / "run_benchmark.py"), "--set", E["set"], "--n", str(E["n"]),
           "--k", str(E["k"]), "--models", adapter, "--profile", E["profile"], "--run-name", str(run_dir),
           "--stage", stage]
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {' '.join(cmd)}  (FT_MODEL_DIR={model_dir}, env {env_extra})\n")
        fh.flush()
        rc = subprocess.run(cmd, env=env, cwd=str(paths.REPO), stdout=fh, stderr=subprocess.STDOUT).returncode
    out = Path(run_dir) / adapter
    if rc != 0 or not out.exists():
        raise SystemExit(f"generation into {run_dir} failed (exit {rc}); see {log_file}")
    if stage in ("both", "eval") and not (out / "results" / "run_report.json").exists():
        raise SystemExit(f"the raw evaluation of {out} did not finish; see {log_file}")
    return out


def rows_of(E: dict) -> list[dict]:
    from rdsp import system as S
    return S.bench_rows(E["set"], E["n"])


def dsp(raw_dir: Path, dst: Path, E: dict, log_name: str) -> Path:
    """raw_dir's samples rendered by the DSP stage (claims of E['claims']) -> dst, then scored (E['profile'])."""
    from conv.dsp_io import VARIANTS, caps
    from rdsp import system as S
    rows = rows_of(E)
    C = E["claims"]
    cl = S.claims_for(rows, C["converter"], (paths.REPO / C["claims_config"]).resolve(), f"claims_{log_name}.log")
    atoms, grounding = S.atomics(rows, cl, C.get("ground_numbers", True))
    texts = {r["id"]: r["text"] for r in rows}
    ids = [r["id"] for r in rows]
    log(f"DSP stage on {raw_dir}: {len(ids)} items x {E['k']} ({grounding})")
    return S.render_eval(raw_dir, Path(dst), ids, E["k"], atoms, texts, VARIANTS[E["dsp_groups"]], caps(E["caps"]),
                         E["cpu_workers"], E["profile"], f"eval_{log_name}.log")


def evaluate_arm(arm: dict, E: dict, out_root: Path, log_file: Path) -> dict:
    """One arm {name, adapter, model_dir, env}: raw samples + scores, then the DSP render + scores.
    -> {"raw": <raw dir>, "dsp": <dsp dir>}."""
    run_dir = Path(out_root) / f"eval_{arm['name']}"
    raw = generate(run_dir, arm["adapter"], Path(arm["model_dir"]) if arm.get("model_dir") else None, arm.get("env", {}),
                   E, log_file)
    out = {"raw": str(raw)}
    if E.get("with_dsp", True) and arm.get("with_dsp", True):
        out["dsp"] = str(dsp(raw, run_dir / "dsp", E, f"{Path(out_root).name}_{arm['name']}"))
    return out


def probe(run_dir: Path, adapter: str, model_dir: Path | None, env_extra: dict, P: dict, log_file: Path) -> Path:
    """A probe run (raw only): P = {set, n, k, profile}. Returns the results folder."""
    E = {"set": P["set"], "n": P["n"], "k": P["k"], "profile": P["profile"]}
    return generate(run_dir, adapter, model_dir, env_extra, E, log_file) / "results"
