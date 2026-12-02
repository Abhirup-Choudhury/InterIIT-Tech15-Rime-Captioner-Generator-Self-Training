"""Stage A: DSP rendering of the existing base_v2 samples, driven by each description's gold claims, scored with the
real evaluator. Resumable: finished renders and evaluations are skipped.

    venv/bin/python generator_dsp/run_stage_a.py --smoke               # 2 items x 2 samples, every stage (~10 min)
    venv/bin/python generator_dsp/run_stage_a.py                       # configs/stage_a.json: 100 items x 10, all variants
    venv/bin/python generator_dsp/run_stage_a.py --stages render       # rendering only (CPU, no GPU needed)
    venv/bin/python generator_dsp/run_stage_a.py --variants all pitch --stages eval report

Stages:
  render  for each variant, every (item, sample) of base_v2 -> runs/<run>/<variant>/<clip>/<k>.wav (CPU processes);
          per-sample logs in render_log.jsonl
  eval    generator_eval `run` on each variant folder: the benchmark's own environment (local judge, same profile as
          base_v2), so the numbers are comparable with base_v2 item by item (GPU; ~10 min per 1,000 samples)
  report  reports/<run>.md: paired differences vs the raw samples, DSP claims by group, CER, natural-speech checks,
          naturalness proxy, what the renderer did; a blind listening sheet"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dsp import paths                                    # noqa: E402  (sys.path + the eval environment)
from dsp.paths import BENCH, EVAL, LOGS, MAIN_PY, RUNS    # noqa: E402

BASE_RUN = BENCH / "runs" / "ft_eval500_base_v2"
BASE_DIR = BASE_RUN / "indic-parler-tts"
ALL = ["timeline", "pitch", "onset", "loudness", "room", "noise", "channel"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def h01(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16 ** 12


def pick_items(cfg: dict) -> list[str]:
    """n eval_500 items of base_v2, half Hindi half Tamil, a fixed pseudo-random pick."""
    ids = [l.strip() for l in open(BASE_RUN / "items.txt", encoding="utf-8") if l.strip()]
    n = cfg["n_items"]
    hi = sorted((i for i in ids if i.startswith("hi_")), key=lambda i: h01("stage_a|" + i))[: n // 2]
    ta = sorted((i for i in ids if i.startswith("ta_")), key=lambda i: h01("stage_a|" + i))[: n - n // 2]
    return sorted(hi + ta)


def claims_of(items: list[str]) -> dict:
    from core import data
    from relevance import claims as CL
    con = data.connect()
    out = {}
    for cid in items:
        it = data.load_item(con, cid)
        out[cid] = (CL.flatten(it["claims_json"]), data.reference_text(it.get("transcript") or it.get("text") or ""))
    return out


def render(cfg: dict, name: str, items: list[str], claims: dict) -> None:
    from dsp.render import job
    v = cfg["variants"][name]
    groups = ALL if v["groups"] == "all" else v["groups"]
    caps = cfg["caps"][v.get("caps", "default")]
    vd = RUNS / cfg["run"] / name
    jobs = []
    for cid in items:
        (vd / cid).mkdir(parents=True, exist_ok=True)
        for k in range(cfg["k"]):
            dst = vd / cid / f"{k}.wav"
            if not dst.exists():
                seed = int(hashlib.sha256(f"{cid}|{k}".encode()).hexdigest()[:8], 16)     # same noise across variants
                jobs.append((str(BASE_DIR / cid / f"{k}.wav"), str(dst), claims[cid][0], claims[cid][1], groups, caps,
                             seed, f"{cid}|{k}"))
    if not jobs:
        log(f"render {name}: all {len(items) * cfg['k']} samples already there")
        return
    t0 = time.time()
    with ProcessPoolExecutor(cfg["cpu_workers"]) as ex, open(vd / "render_log.jsonl", "a", encoding="utf-8") as fh:
        for i, r in enumerate(ex.map(job, jobs, chunksize=2), 1):
            fh.write(json.dumps(r) + "\n")
            if i % 200 == 0 or i == len(jobs):
                log(f"render {name}: {i}/{len(jobs)} samples ({time.time() - t0:.0f} s)")


def evaluate(cfg: dict, name: str, items_file: Path) -> None:
    from bench.evaluate import eval_env
    vd = RUNS / cfg["run"] / name
    if (vd / "results" / "run_report.json").exists():
        log(f"eval {name}: done earlier, skipped")
        return
    cmd = [str(MAIN_PY), "cli.py", "run", "--run-dir", str(vd), "--mode", "eval", "--profile", cfg["profile"],
           "--items", str(items_file), "--ckpt-hash", f"dsp-stage-a:{cfg['run']}:{name}"]
    LOGS.mkdir(exist_ok=True)
    lf = LOGS / f"eval_{cfg['run']}_{name}.log"
    log(f"eval {name}: {' '.join(cmd)}  (log {lf})")
    with open(lf, "a", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=str(EVAL), env=eval_env(), stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"eval {name} failed (exit {rc}); see {lf}")
    rep = json.loads((vd / "results" / "run_report.json").read_text())
    log(f"eval {name}: points {rep['points']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help="configs/smoke.json")
    ap.add_argument("--config")
    ap.add_argument("--stages", nargs="*", default=["render", "eval", "report"], choices=["render", "eval", "report"])
    ap.add_argument("--variants", nargs="*", help="default: every variant of the config")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config or HERE / "configs" / ("smoke.json" if a.smoke else "stage_a.json")).read_text())
    names = a.variants or list(cfg["variants"])
    items = pick_items(cfg)
    root = RUNS / cfg["run"]
    root.mkdir(parents=True, exist_ok=True)
    items_file = root / "items.txt"
    items_file.write_text("\n".join(items) + "\n")
    log(f"Stage A '{cfg['run']}': {len(items)} items x {cfg['k']} samples of {BASE_DIR}; variants {names}")
    if "render" in a.stages:
        claims = claims_of(items)
        for n in names:
            render(cfg, n, items, claims)
    if "eval" in a.stages:
        for n in names:
            evaluate(cfg, n, items_file)
    if "report" in a.stages:
        from dsp.report import build
        print(build({**cfg, "variants": {n: cfg["variants"][n] for n in names}}, BASE_DIR, root, items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
