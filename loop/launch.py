#!/usr/bin/env python
"""Launcher of the alternating captioner <-> generator RL loop (use it through loop/train; modelled on rime_grpo's).

  loop/train --check                       self-test on both GPUs: 4 steps with stop + resume, then assertions
  loop/train --hours 20                    train on loop/data/train (sample_10k) for a 20 h budget
  loop/train --set captioner.lr=3e-5 --set eval.every=30
  loop/train --config loop/configs/bench64.yaml
  loop/train --resume auto | --resume <run>     continue an interrupted run (same data order and schedule)
  loop/train --prepare-only                build records / rubric truth / measurements, call the converter once
  loop/train --show-config [other flags]   print the resolved hyperparameters and exit

Every hyperparameter is in loop/configs/default.yaml; --set key=value changes one for a run.
A run lives in loop/runs/<run_name>/: train.log, train_log.jsonl, eval_log.jsonl, plots/dashboard.png, tb/, ckpt/,
samples/, best/, final/.  Ctrl-C once: the current step finishes, a checkpoint is written, the run stops. Twice: kill.
"""
import argparse
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

LOOP = Path(__file__).resolve().parent
ROOT = LOOP.parent
sys.path.insert(0, str(LOOP))
import ckpt as CK  # noqa: E402
import config as C  # noqa: E402
import scoreboard as SB  # noqa: E402

PY = str(ROOT / "rime_grpo" / ".venv" / "bin" / "python")
RUNS = LOOP / "runs"
CHECK_SET = {"data.limit": 32, "captioner.clips_per_step": 4, "generator.descriptions_per_step": 4,
             "run.max_steps": 4, "run.max_hours": 0, "ckpt.every": 2, "eval.every": 2,
             "eval.clips": 8, "log.plots_every": 1, "log.samples_every": 1, "converter.max_usd": 1.0}
# measured on this box at full step sizes (loop/runs/bench64_v3, 2026-12-01), used only for the plan printed before a run
EST_STEP_S = {"P1": 215.0, "P2": 160.0}
EST_STEP_USD = {"P1": 0.077, "P2": 0.037}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", help="training clip list loop/data/<subset>.txt (default: train)")
    ap.add_argument("--limit", type=int, help="train on the first N clips (after a seeded order); 0 = all")
    ap.add_argument("--steps", type=int, help="stop after N steps, P1 and P2 counted (run.max_steps)")
    ap.add_argument("--hours", type=float, help="wall-clock budget (run.max_hours)")
    ap.add_argument("--gpus", help="GPU ids, one trainer process each, e.g. 0,1")
    ap.add_argument("--hw", default="ada2x48", help="hardware profile in loop/configs/hw/")
    ap.add_argument("--config", help="experiment YAML with the keys to change")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run-name")
    ap.add_argument("--resume", metavar="RUN|auto", help="continue loop/runs/<RUN> from its last checkpoint")
    ap.add_argument("--from-step", type=int, metavar="N",
                    help="with --resume RUN --run-name NEW: continue from RUN's checkpoint of step N in a new folder")
    ap.add_argument("--check", action="store_true", help="self-test: tiny run with stop + resume, then assertions")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--show-config", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--status", metavar="RUN", help="progress, expected finish and latest scores of a run")
    ap.add_argument("--export-best", metavar="RUN", help="(re)build the standalone best models of a run")
    return ap.parse_args()


def flags_of(a) -> dict:
    f = {"data.subset": a.subset, "data.limit": a.limit, "run.max_steps": a.steps, "run.max_hours": a.hours,
         "run_name": a.run_name}
    if a.verbose:
        f["log.verbose"] = "true"
    return f


def env_file_vars() -> dict:
    out = {}
    p = ROOT / "rime_grpo" / ".env"
    if p.is_file():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def find_resume(arg: str) -> Path:
    if arg != "auto":
        p = Path(arg)
        p = p if p.is_dir() else RUNS / arg
        if not (p / "config.resolved.yaml").is_file():
            sys.exit(f"{arg}: not a run directory (no config.resolved.yaml)")
        return p.resolve()
    runs = [d for d in RUNS.iterdir() if d.is_dir() and (d / "config.resolved.yaml").is_file() and CK.latest(d)
            and not (d / "finished.json").exists()]
    if not runs:
        sys.exit("--resume auto: no unfinished run with a checkpoint under loop/runs/")
    return max(runs, key=lambda d: CK.latest(d).stat().st_mtime).resolve()


def fork_run(src: Path, step: int, name: str) -> Path:
    """A new run folder that continues from src's checkpoint of `step`: that checkpoint, the logs up to it and the best
    models so far. src is only read."""
    ck = src / "ckpt" / f"step_{step:06d}"
    if not (ck / "state.json").is_file():
        sys.exit(f"{src.name} has no checkpoint of step {step}; it has: {CK.list_steps(src)}")
    dst = RUNS / name
    if dst.exists():
        sys.exit(f"loop/runs/{name} already exists: continue it with loop/train --resume {name}, or pick another name")
    (dst / "ckpt").mkdir(parents=True)
    shutil.copytree(ck, dst / "ckpt" / ck.name)
    if (src / "best").is_dir():
        shutil.copytree(src / "best", dst / "best", ignore=shutil.ignore_patterns("captioner_merged", "BEST.json"))
    for f in ("noise_floor.json",):
        if (src / f).is_file():
            shutil.copy2(src / f, dst / f)
    for f in ("train_log.jsonl", "eval_log.jsonl", "timing.jsonl", "memory.jsonl", "converter.jsonl"):
        rows = [r for r in read_jsonl(src / f) if r["step"] <= step]
        (dst / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (dst / "eval").mkdir()
    for f in (src / "eval").glob("step_*.jsonl"):
        if int(f.stem.split("_")[1]) <= step:
            shutil.copy2(f, dst / "eval" / f.name)
    (dst / "forked_from.json").write_text(json.dumps({"run": src.name, "step": step}))
    return dst


def show_config(cfg: dict) -> None:
    changed = C.diff(cfg)
    say("hyperparameters (changed from loop/configs/default.yaml are marked *):")
    for k, v in C.flatten(cfg).items():
        mark = "*" if k in changed else " "
        say(f"  {mark} {k:34s} {v}" + (f"      (default {changed[k][0]})" if k in changed else ""))


def prepare_data(cfg: dict) -> None:
    """Records, rubric truth and real-audio measurements (each built once)."""
    t0 = time.perf_counter()
    data = LOOP / "data"
    steps = [("records", data / "records.jsonl", "dataset.py"), ("rubric truth", data / "truth" / "info.json", "truth.py"),
             ("real-audio measurements", data / "gt_measure.jsonl", "gt_measure.py")]
    for what, marker, script in steps:
        if not marker.is_file():
            say(f"data: building {what} (loop/{script}) ...")
            if subprocess.run([PY, str(LOOP / script)], cwd=ROOT).returncode:
                sys.exit(f"loop/{script} failed")
    count = lambda name: sum(1 for x in open(data / f"{name}.txt") if x.strip())  # noqa: E731
    sub, held = cfg["data"]["subset"], cfg["data"]["eval_subset"]
    n = count(sub)
    if cfg["data"]["limit"]:
        n = min(n, cfg["data"]["limit"])
    say(f"data: {n} training clips (subset {sub}), {min(count(held), cfg['eval']['clips'])} held out (subset {held}); "
        f"{time.perf_counter() - t0:.0f} s")
    for p in (ROOT / cfg["captioner"]["model"] / "model.safetensors.index.json", ROOT / cfg["generator"]["ckpt"] / "ema.pt"):
        if not p.is_file():
            sys.exit(f"missing model file {p}")


def preflight(cfg: dict, env: dict) -> None:
    """One conversion with the run's profile, and the key's remaining credit."""
    code = ("import sys; sys.path.insert(0, 'loop'); from converter_client import Converter\n"
            f"c = Converter(profile={str(ROOT / cfg['converter']['profile'])!r})\n"
            "r = c.convert([('x', 'A man in his thirties explaining a route calmly, median pitch about 120 Hz.')])['x']\n"
            "s = c.take_stats()\n"
            "print('OK' if r['ok'] and r['claims'] else 'FAIL', c.cfg.model, len(r['claims'] or []), s['latency_p50'], "
            "round(s['cost_usd'], 5), r['error'] or '')\n")
    res = subprocess.run([PY, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    last = (res.stdout.strip().splitlines() or ["FAIL"])[-1]
    if not last.startswith("OK"):
        sys.exit(f"converter preflight failed: {last}\n{res.stderr[-1500:]}")
    _, model, n, lat, usd = last.split()[:5]
    say(f"converter: {model} ok ({n} claims, {float(lat):.1f} s, ${float(usd):.5f})")
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                     headers={"Authorization": f"Bearer {env['OPENROUTER_API_KEY']}"})
        d = json.load(urllib.request.urlopen(req, timeout=20))["data"]
        if d.get("limit_remaining") is not None:
            say(f"API key: ${d['limit_remaining']:.2f} of ${d['limit']:.2f} left")
            return d["limit_remaining"]
    except Exception as e:  # noqa: BLE001
        say(f"API key: could not read the remaining credit ({type(e).__name__})")
    return None


def plan(cfg: dict, remaining) -> None:
    r, pat = cfg["run"], cfg["run"]["pattern"]
    scale = {"P1": cfg["captioner"]["clips_per_step"] * cfg["captioner"]["G"] / 128,       # samples per step
             "P2": cfg["generator"]["descriptions_per_step"] * cfg["generator"]["G"] / 128}
    sec = sum(EST_STEP_S[p] * scale[p] for p in pat) / len(pat)
    usd = sum(EST_STEP_USD[p] * scale[p] for p in pat) / len(pat)
    every = cfg["eval"]["every"]
    ev_s, ev_usd = (128.0, 0.035) if every else (0.0, 0.0)         # one held-out evaluation on 64 clips
    steps = []
    if r["max_steps"]:
        steps.append(r["max_steps"])
    if r["max_hours"]:                                              # evaluations take their share of the time budget
        steps.append(int((r["max_hours"] * 3600 - r["stop_margin_min"] * 60) / (sec + ev_s / max(1, every))))
    n = max(0, min(steps)) if steps else 0
    n -= n % len(pat)                                               # runs end after a full captioner + generator step
    evals = (math.ceil(n / every) + int(cfg["eval"]["at_start"])) if every else 0
    p1 = sum(1 for i in range(n) if pat[i % len(pat)] == "P1")
    say(f"plan (estimate): {n} half-steps = {p1} steps of captioner + generator ({p1 * cfg['captioner']['clips_per_step']} "
        f"clips + {(n - p1) * cfg['generator']['descriptions_per_step']} clips), {evals} held-out evaluations, "
        f"{(n * sec + evals * ev_s) / 3600:.1f} h, converter about ${n * usd + evals * ev_usd:.0f}")
    cap = cfg["converter"]["max_usd"]
    if remaining is not None and n * usd + evals * ev_usd > min(remaining, cap or remaining):
        say(f"  WARNING: the projected converter spend is above what is left (${remaining:.2f}) or the cap (${cap}); "
            "the run stops by itself at the cap")


def follow(paths: list[Path], offsets: dict) -> None:
    for p in paths:
        if not p.is_file():
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            f.seek(offsets.get(p, 0))
            chunk = f.read()
            offsets[p] = f.tell()
        if chunk:
            sys.stdout.write(chunk)
            sys.stdout.flush()


def launch(cfg: dict, run_dir: Path, resume_from, env_base: dict, stop_after: int = 0) -> int:
    gpus, aff = cfg["hw"]["gpus"], cfg["hw"]["cpu_affinity"]
    world = len(gpus)
    t_launch = time.time()
    key = secrets.token_hex(16)
    sock = Path(f"/tmp/loop_comm_{os.getpid()}.sock")
    if sock.exists():
        sock.unlink()
    port_base = 29700 + (os.getpid() % 200) * 10
    procs = []
    for r, gpu in enumerate(gpus):
        env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu), LOOP_GPU=str(gpu), LOOP_COMM_KEY=key, LOOP_SOCK=str(sock),
                   LOOP_PORT_BASE=str(port_base), LOOP_CPUS=aff[r] if aff else "", PYTHONUNBUFFERED="1",
                   LOOP_STOP_AFTER_STEP=str(stop_after), HF_HUB_OFFLINE="1")
        cmd = [PY, str(LOOP / "trainer.py"), "--run-dir", str(run_dir), "--rank", str(r), "--world", str(world)]
        if resume_from:
            cmd += ["--resume-from", str(resume_from)]
        out = open(run_dir / f"stdout.rank{r}.log", "a")
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True))
    say(f"started {world} trainer process(es) on GPU {', '.join(map(str, gpus))}; loading models (~2 min) ...")
    hits = {"n": 0}

    def on_int(_s, _f):
        hits["n"] += 1
        if hits["n"] == 1:
            say("\nCtrl-C: the current step will finish, then a checkpoint is written (Ctrl-C again to kill)")
            for p in procs:
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
        else:
            for p in procs:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
    old_int, old_term = signal.signal(signal.SIGINT, on_int), signal.signal(signal.SIGTERM, on_int)
    logs = [run_dir / f"rank{r}.log" for r in range(world)] if cfg["log"]["verbose"] else [run_dir / "train.log"]
    offsets = {p: (p.stat().st_size if p.is_file() else 0) for p in logs}
    code, bad = 0, []
    try:
        while True:
            follow(logs, offsets)
            states = [p.poll() for p in procs]
            bad = [(r, s) for r, s in enumerate(states) if s not in (None, 0)]
            if bad:
                code = bad[0][1] or 1
                # a crash signal (a CUDA allocator segfault at interpreter exit has happened after a finished run): give the
                # other GPU's process time to finish writing before anything is killed
                grace = time.time() + (180 if code < 0 else 2)
                while time.time() < grace and any(p.poll() is None for p in procs):
                    follow(logs, offsets)
                    time.sleep(1.0)
                for p in procs:
                    if p.poll() is None:
                        os.killpg(p.pid, signal.SIGKILL)
                break
            if all(s == 0 for s in states):
                break
            time.sleep(1.0)
        follow(logs, offsets)
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        if sock.exists():
            sock.unlink()
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
    pj = run_dir / "progress.json"
    if code and code < 0 and pj.is_file() and pj.stat().st_mtime >= t_launch \
            and json.loads(pj.read_text()).get("status") in ("finished", "stopped"):
        say(f"\nnote: a trainer process crashed with signal {-code} while shutting down, after the run had finished and "
            "saved everything this session; ignored")
        code = 0
    if code:
        r = bad[0][0]
        say(f"\ntrainer process of GPU {gpus[r]} failed (exit {code}). Last lines of {run_dir.name}/rank{r}.log:")
        for f in (run_dir / f"rank{r}.log", run_dir / f"stdout.rank{r}.log"):
            if f.is_file():
                tail = f.read_text(errors="replace").splitlines()[-25:]
                say("\n".join("  " + x[:400] for x in tail))
                if any("Traceback" in x or "Error" in x for x in tail):
                    break
    return code


def read_jsonl(p: Path) -> list:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.is_file() else []


def summarize(run_dir: Path) -> None:
    rows = read_jsonl(run_dir / "train_log.jsonl")
    if not rows:
        return
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    say(f"\nsummary of {run_dir.name}: {len(rows)} steps")
    for ph in ("P1", "P2"):
        rs = [r for r in rows if r["phase"] == ph]
        if not rs:
            continue
        names = sorted({k for r in rs for k in r["seconds"] if k != "step_total"},
                       key=lambda k: -mean([r["seconds"].get(k, 0) for r in rs]))
        say(f"  {ph}: {mean([r['seconds']['step_total'] for r in rs]):.1f} s per step   "
            + "  ".join(f"{k} {mean([r['seconds'].get(k, 0) for r in rs]):.1f}" for k in names[:7]))
        say(f"      peak GPU memory {max(v for r in rs for v in r['gpu_gib'].values()):.1f} GiB")
    calls = sum(r["converter"]["calls"] for r in rows)
    say(f"  converter: ${rows[-1]['converter_usd_total']:.4f}, {calls} calls, "
        f"{sum(r['converter']['retries'] for r in rows)} retries, {sum(r['converter']['failed_items'] for r in rows)} failed")
    evals = read_jsonl(run_dir / "eval_log.jsonl")
    if evals:
        say("\nheld-out scores:\n" + SB.format_table(evals))
        for m in ("captioner", "generator"):
            info = SB.read_info(run_dir, m)
            if info:
                say(f"  best {m}: A+B step {info['step_AB']:g}, {info['metric']} {info['score']:.3f} -> "
                    f"{run_dir.relative_to(ROOT)}/{info['weights']}")
        say(f"  full table: {run_dir.relative_to(ROOT)}/scores.csv")
    say(f"  dashboard: {run_dir.relative_to(ROOT)}/plots/dashboard.png    tensorboard --logdir {run_dir.relative_to(ROOT)}/tb")


def verify_check(run_dir: Path, cfg: dict) -> int:
    rows = read_jsonl(run_dir / "train_log.jsonl")
    evals = read_jsonl(run_dir / "eval_log.jsonl")
    log = (run_dir / "train.log").read_text(errors="replace")
    fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)  # noqa: E731
    p1 = [r for r in rows if r["phase"] == "P1"]
    p2 = [r for r in rows if r["phase"] == "P2"]
    loaded = run_dir / "final" / "generator"
    load_ok = False
    if (loaded / "ema.pt").is_file():
        code = ("import sys; sys.path[:0] = ['loop', 'loop/.deps', 'generator_map_v2_code/generator_f5', "
                "'generator_map_v2_code/generator_f5_ctrl', 'generator_map_v2_code/generator_parser3']\n"
                f"from f5ctrl.model import load_trained; load_trained({str(loaded)!r}, 'cpu'); print('LOADED')\n")
        load_ok = "LOADED" in subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout
    def scores_ok() -> bool:
        if not (run_dir / "scores.csv").is_file() or len(SB.table(evals)) != 3:
            return False
        first, last = evals[0], evals[-1]
        return (first["cap_change_start"]["delta"] == 0 and first["gen_change_start"]["delta"] == 0
                and abs(last["cap_change_start"]["delta"] - (last["cap_score_x10"] - first["cap_score_x10"])) < 2e-3
                and last["baseline_step"] == 0)

    def exported() -> bool:
        p = run_dir / "best" / "BEST.json"
        if not p.is_file():
            return False
        v = json.loads(p.read_text())
        return (ROOT / v["captioner"]["model"] / "model.safetensors.index.json").is_file() \
            and (ROOT / v["generator"]["model"] / "ema.pt").is_file()

    def best_ok() -> bool:
        cap, gn = SB.read_info(run_dir, "captioner"), SB.read_info(run_dir, "generator")
        if not cap or not gn:
            return False
        top = max(evals, key=lambda e: e["cap_score_x10"])
        starred = [e for e in evals if e["best_generator"]]
        return (cap["score"] == top["cap_score_x10"] and bool(starred) and gn["step"] == starred[-1]["step"]
                and gn["score"] == max(e["gen_rel_dsp"] for e in starred))

    checks = [
        ("4 steps logged, alternating P1 P2", [(r["step"], r["phase"]) for r in rows] ==
         [(1, "P1"), (2, "P2"), (3, "P1"), (4, "P2")]),
        ("batches 1, 2, 3, 4 used in order, no clip shared between any two halves",
         [r["batch"] for r in rows] == [1, 2, 3, 4]
         and len({c for r in rows for c in r["clip_ids"]}) == sum(len(r["clip_ids"]) for r in rows)),
        ("rewards finite", all(fin(r["reward"]) for r in p1) and all(fin(r["rel_dsp"]) for r in p2)),
        ("both models get non-zero gradients", all(r["grad_norm"] > 0 for r in rows)),
        ("no failed conversions", all(r["converter"]["failed_items"] == 0 for r in rows)),
        (f"vLLM weight-sync check below {cfg['captioner']['sync_check_max_abs']}",
         all(r["sync_lp_abs"] <= cfg["captioner"]["sync_check_max_abs"] for r in p1)),
        ("captioner KL grows from 0 after the first update", len(p1) == 2 and p1[1]["kl_per_tok"] > p1[0]["kl_per_tok"]),
        ("stopped after step 2 and resumed from its checkpoint", "resumed from step_000002" in log),
        ("resume restored both models' weights exactly", "restored weights of both models verified" in log),
        ("checkpoints of steps 2 and 4 exist", all((run_dir / "ckpt" / f"step_{s:06d}" / "state.json").is_file()
                                                   for s in (2, 4))),
        ("final captioner adapter saved", (run_dir / "final" / "captioner_lora" / "adapter_config.json").is_file()),
        ("final generator loads with f5ctrl.model.load_trained", load_ok),
        ("held-out evaluation ran at start, step 2 and step 4", [e["step"] for e in evals] == [0, 2, 4]
         and all(fin(e["cap_score_x10"]) and fin(e["gen_rel_dsp"]) for e in evals)),
        ("best checkpoints exported", (run_dir / "best" / "captioner_lora" / "adapter_config.json").is_file()
         and (run_dir / "best" / "generator" / "ema.pt").is_file()),
        ("scores.csv holds both models' scores and their change since step 0 (kept across the resume)", scores_ok()),
        ("best/*_info.json name the best evaluated captioner and generator", best_ok()),
        ("second evaluation before training measured the noise floor", (run_dir / "noise_floor.json").is_file()
         and all(e.get("noise") for e in evals[1:])),
        ("best models exported at the end (best/BEST.json and their files)", exported()),
        ("held-out captions and per-clip scores saved", len(list((run_dir / "eval").glob("step_*.jsonl"))) == 3),
        ("dashboard and TensorBoard written", (run_dir / "plots" / "dashboard.png").is_file()
         and any((run_dir / "tb").glob("events.*"))),
        ("samples written", any((run_dir / "samples").glob("step_*.jsonl"))),
        ("run marked finished", (run_dir / "finished.json").is_file()),
    ]
    say("\nself-test:")
    for name, ok in checks:
        say(f"  {'PASS' if ok else 'FAIL'}  {name}")
    ok = all(c for _, c in checks)
    say("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


def export_best(run_dir: Path) -> bool:
    """After a run: the best captioner as a standalone model (best LoRA merged into the base) next to the best generator
    (already merged), and best/BEST.json naming both."""
    cfg = C.load_resolved(run_dir / "config.resolved.yaml")
    cap, gen = SB.read_info(run_dir, "captioner"), SB.read_info(run_dir, "generator")
    if not cap or not gen:
        say("export: no best models recorded (no held-out evaluation ran)")
        return False
    rel = lambda p: str(Path(p).resolve().relative_to(ROOT))  # noqa: E731
    base = ROOT / cfg["captioner"]["model"]
    merged = run_dir / "best" / "captioner_merged"
    if cap["step"] == 0:
        cap_model = rel(base)                       # no update beat the starting model: nothing to merge
        say(f"export: the best captioner is the starting model itself ({cap_model})")
    else:
        say("export: merging the best captioner LoRA into its base model (about 1-2 minutes) ...")
        res = subprocess.run([PY, str(LOOP / "merge_step200.py"), "--base", str(base), "--adapter",
                              str(run_dir / "best" / "captioner_lora"), "--out", str(merged), "--allow-unchanged",
                              "--what", f"best captioner of loop run {run_dir.name} (step {cap['step']}) merged into "
                              f"{cfg['captioner']['model']}"], cwd=ROOT, capture_output=True, text=True)
        if res.returncode:
            say("export: merge FAILED (the LoRA in best/captioner_lora is intact)\n" + res.stderr[-1500:])
            return False
        cap_model = rel(merged)
    noise = json.loads((run_dir / "noise_floor.json").read_text()) if (run_dir / "noise_floor.json").is_file() else None
    verdict = {}
    for name, info in (("captioner", cap), ("generator", gen)):
        gain = info["change_from_start"]["delta"]
        band = noise[name]["band"] if noise else None
        ch = info["change_from_start"]
        # a real improvement: larger than run-to-run noise AND the 95 % interval over the held-out clips is above 0
        real = None if band is None or gain is None else bool(gain > band and ch["lo"] > 0)
        verdict[name] = {"step": info["step"], "step_AB": info["step_AB"], "metric": info["metric"], "score": info["score"],
                         "change_from_start": ch, "noise_band": band, "clear_improvement": real}
    verdict["captioner"]["model"] = cap_model
    verdict["generator"]["model"] = rel(run_dir / "best" / "generator")
    (run_dir / "best" / "BEST.json").write_text(json.dumps(verdict, indent=1))
    say("best models:")
    for name in ("captioner", "generator"):
        v = verdict[name]
        ch = v["change_from_start"]
        say(f"  {name}: {v['model']}   (A+B step {v['step_AB']:g}, {v['metric']} {v['score']:.3f}, change since start "
            f"{ch['delta']:+.3f} [{ch['lo']:+.3f}, {ch['hi']:+.3f}], noise band +-{v['noise_band']}: "
            f"{'a clear improvement' if v['clear_improvement'] else 'NOT clearly better than the start'})")
    return True


def status(name: str) -> None:
    run_dir = find_resume(name)
    pid_file = run_dir / "launcher.pid"
    alive = False
    if pid_file.is_file():
        try:
            os.kill(int(pid_file.read_text()), 0)
            alive = True
        except (OSError, ValueError):
            alive = False
    p = json.loads((run_dir / "progress.json").read_text()) if (run_dir / "progress.json").is_file() else None
    say(f"run {run_dir.name}: {'RUNNING' if alive else 'not running'}" + (f" ({p['status']})" if p else " (loading)"))
    if p:
        if p["of"]:
            done = p["step"] / p["of"]
            say(f"  [{'#' * int(done * 40):40s}] {100 * done:5.1f}%   step {p['step_AB']} of {p['of_AB']} (A+B)")
        say(f"  trained {p['hours']:.2f} h" + (f", about {p['hours_left']:.1f} h left, finish about {p['finish_at']}"
                                               if p["hours_left"] is not None and alive else "")
            + f"; converter ${p['converter_usd']:.2f}; updated {p['updated']}")
    if p and p.get("rollbacks"):
        say(f"  captioner rollbacks: {p['rollbacks']}" + ("; the captioner is FROZEN" if p.get("captioner_frozen") else ""))
    evals = read_jsonl(run_dir / "eval_log.jsonl")
    if evals:
        say(SB.format_table(evals))
    log = run_dir / "train.log"
    if log.is_file():
        lines = [x for x in log.read_text(errors="replace").splitlines()
                 if " step " in x or "EVAL" in x or "Error" in x or "ROLLBACK" in x]
        for x in lines[-3:]:
            say("  " + x[:230])


def main() -> None:
    a = parse_args()
    if a.status:
        status(a.status)
        return
    if a.export_best:
        sys.exit(0 if export_best(find_resume(a.export_best)) else 1)
    overrides = list(a.set)
    resume_ckpt = None
    try:
        if a.resume:
            run_dir = find_resume(a.resume)
            saved = C.load_resolved(run_dir / "config.resolved.yaml")
            cfg = C.load_resolved(run_dir / "config.resolved.yaml")
            for k, v in flags_of(a).items():
                if v is not None and k != "run_name":
                    C.apply_sets(cfg, [f"{k}={v}"])
            C.apply_sets(cfg, overrides)
            if a.gpus:
                cfg["hw"]["gpus"] = [int(x) for x in a.gpus.split(",")]
            C.validate(cfg)
            changes = C.diff(cfg, saved)
            bad = C.unsafe_changes(changes)
            if bad:
                sys.exit("these settings cannot change when resuming (they change the data order, the models or the batch):\n"
                         + "\n".join(f"  {k}: {o} -> {n}" for k, (o, n) in bad.items()))
            if a.from_step is not None:
                if not a.run_name:
                    sys.exit("--from-step needs --run-name <new run>")
                run_dir = fork_run(run_dir, a.from_step, a.run_name)
                cfg["run_name"] = a.run_name
                say(f"new run {run_dir.relative_to(ROOT)}, continuing from step {a.from_step} of {a.resume}")
            resume_ckpt = CK.latest(run_dir)
            if resume_ckpt is None:
                sys.exit(f"{run_dir.name} has no checkpoint to resume from")
            say(f"resuming {run_dir.relative_to(ROOT)} from {resume_ckpt.name}"
                + ("; changed: " + ", ".join(f"{k}={n}" for k, (o, n) in changes.items()) if changes else ""))
            C.save(cfg, run_dir / "config.resolved.yaml")
            (run_dir / "finished.json").unlink(missing_ok=True)
        else:
            if a.check:
                overrides = [f"{k}={v}" for k, v in CHECK_SET.items()] + overrides
            cfg = C.build(a.hw, a.config, overrides, flags_of(a))
            if a.gpus:
                cfg["hw"]["gpus"] = [int(x) for x in a.gpus.split(",")]
                if cfg["hw"]["cpu_affinity"] and len(cfg["hw"]["cpu_affinity"]) != len(cfg["hw"]["gpus"]):
                    cfg["hw"]["cpu_affinity"] = []
                C.validate(cfg)
            if a.show_config:
                show_config(cfg)
                return
            if not cfg["run_name"]:
                cfg["run_name"] = f"{'check' if a.check else 'alt'}_{datetime.now().strftime('%m%d_%H%M%S')}"
            run_dir = RUNS / cfg["run_name"]
            if (run_dir / "train_log.jsonl").exists():
                sys.exit(f"loop/runs/{cfg['run_name']} already has a training log: use --resume {cfg['run_name']} "
                         "or another --run-name")
            run_dir.mkdir(parents=True, exist_ok=True)
            C.save(cfg, run_dir / "config.resolved.yaml")
    except C.ConfigError as e:
        sys.exit("config error: " + str(e).replace("configs/train/default.yaml", "loop/configs/default.yaml"))

    say(f"run: {run_dir.relative_to(ROOT)}   hardware profile: {cfg['hw']['name']}, GPUs {cfg['hw']['gpus']}")
    changed = C.diff(cfg)
    if changed:
        say("settings changed from the defaults: " + ", ".join(f"{k}={v[1]}" for k, v in changed.items()
                                                                if k != "run_name" and not k.startswith("hw.")))
    env = dict(os.environ)
    for k, v in env_file_vars().items():
        env.setdefault(k, v)
    prepare_data(cfg)
    remaining = preflight(cfg, env)
    if not a.check:
        plan(cfg, remaining)
    free = CK.free_gb(run_dir)
    say(f"disk: {free:.0f} GB free (checkpoints need about 2.5 GB each, best/final exports about 2 GB each)")
    if free < 3 * CK.MIN_FREE_GB:
        sys.exit("not enough free disk")
    if a.prepare_only:
        return
    (run_dir / "launcher.pid").write_text(str(os.getpid()))
    say(f"progress: loop/train --status {cfg['run_name'] or run_dir.name}")

    if a.check and not a.resume:
        code = launch(cfg, run_dir, None, env, stop_after=2)
        if code == 0:
            say("\n--- self-test part 2: resume from the checkpoint of step 2 ---")
            code = launch(cfg, run_dir, CK.latest(run_dir), env)
        summarize(run_dir)
        if code == 0:
            export_best(run_dir)
        sys.exit(code or verify_check(run_dir, cfg))
    code = launch(cfg, run_dir, resume_ckpt, env)
    summarize(run_dir)
    if code == 0 and (run_dir / "finished.json").is_file():
        export_best(run_dir)
    elif code == 0:
        say(f"stopped before the end: continue with loop/train --resume {run_dir.name} "
            f"(or export the best so far: loop/train --export-best {run_dir.name})")
    sys.exit(code)


if __name__ == "__main__":
    main()
