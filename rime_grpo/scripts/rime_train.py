#!/usr/bin/env python
"""GRPO training launcher (use it through ./train).

  ./train --check                                  self-test on both GPUs: 32 clips, 3 steps, stop + resume, ~10 min
  ./train --sample 10k --limit 256                 train on 256 clips of sample_10k
  ./train --sample 20k                             train on all usable clips of sample_20k
  ./train --sample 10k --set rollout.G=4 --set train.lr=2e-5 --steps 100
  ./train --config configs/train/my_run.yaml       an experiment file with the keys you change
  ./train --resume auto | --resume runs/<run>      continue an interrupted run
  ./train --prepare-only --sample 10k --limit 256  build the clip pool and extract the audio, do not train
  ./train --show-config [other flags]              print the resolved hyperparameters and exit

Every hyperparameter is in configs/train/default.yaml; --set key=value changes one for a run.
A run lives in runs/<run_name>/: train.log, train_log.jsonl, plots/dashboard.png, tb/, ckpt/, samples/.
Ctrl-C once: the current step finishes, a checkpoint is written, the run stops. Ctrl-C twice: kill.
"""
import argparse
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.train import ckpt as CK  # noqa: E402
from rime_grpo.train import config as C  # noqa: E402
from rime_grpo.train import data as D  # noqa: E402

PY = str(ROOT / ".venv" / "bin" / "python")
CHECK_SET = {"data.limit": 32, "rollout.G": 4, "train.clips_per_step": 8, "train.max_steps": 3, "ckpt.every": 2,
             "eval.clips": 8, "eval.every": 2, "log.plots_every": 1, "log.samples_every": 1}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", choices=["10k", "20k"], help="clip list: sample_10k.txt or sample_20k.txt")
    ap.add_argument("--limit", type=int, help="train on the first N usable clips (after a seeded shuffle); 0 = all")
    ap.add_argument("--steps", type=int, help="stop after N optimizer steps (train.max_steps)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--gpus", help="GPU ids, one trainer process each, e.g. 0,1 (default: the hardware profile's)")
    ap.add_argument("--hw", default="ada2x48", help="hardware profile in configs/hw/ (ada2x48 = local box, runpod_ada2x48 = RunPod pod)")
    ap.add_argument("--examiner", choices=["api", "local"])
    ap.add_argument("--config", help="experiment YAML with the keys to change")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value")
    ap.add_argument("--run-name")
    ap.add_argument("--resume", metavar="RUN|auto", help="continue runs/<RUN> from its last checkpoint")
    ap.add_argument("--check", action="store_true", help="self-test: tiny run with stop + resume, then assertions")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--show-config", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="per-phase lines of every GPU on the console")
    return ap.parse_args()


def flags_of(a) -> dict:
    f = {"data.sample": a.sample, "data.limit": a.limit, "train.max_steps": a.steps, "train.epochs": a.epochs,
         "examiner.backend": a.examiner, "run_name": a.run_name}
    if a.verbose:
        f["log.verbose"] = "true"
    return f


def find_resume(arg: str) -> Path:
    if arg != "auto":
        p = Path(arg)
        p = p if p.is_dir() else ROOT / "runs" / arg
        if not (p / "config.resolved.yaml").is_file():
            sys.exit(f"{arg}: not a run directory (no config.resolved.yaml)")
        return p.resolve()
    runs = [d for d in (ROOT / "runs").iterdir() if d.is_dir() and CK.latest(d) and not (d / "finished.json").exists()]
    if not runs:
        sys.exit("--resume auto: no unfinished run with a checkpoint under runs/")
    return max(runs, key=lambda d: CK.latest(d).stat().st_mtime).resolve()


def show_config(cfg: dict) -> None:
    changed = C.diff(cfg)
    say("hyperparameters (changed from configs/train/default.yaml are marked *):")
    for k, v in C.flatten(cfg).items():
        mark = "*" if k in changed else " "
        say(f"  {mark} {k:38s} {v}" + (f"      (default {changed[k][0]})" if k in changed else ""))


def prepare_data(cfg: dict, run_dir: Path) -> dict:
    t0 = time.perf_counter()
    train, evalc, rep = D.select(cfg)
    if not train:
        sys.exit("no usable clips: the sample has no clip with a QA entry")
    au = D.extract_audio([c["clip_id"] for c in train + evalc])
    D.write_jsonl(train, run_dir / "train_clips.jsonl")
    D.write_jsonl(evalc, run_dir / "eval_clips.jsonl")
    from rime_grpo.data import prompts as R1P
    (run_dir / "system_prompt.txt").write_text(R1P.system_prompt(), encoding="utf-8")
    rep = dict(rep, audio=au, prepare_seconds=round(time.perf_counter() - t0, 1))
    json.dump(rep, open(run_dir / "data_report.json", "w"), indent=1)
    sk = rep["skipped"]
    say(f"data: sample_{rep['sample']} has {rep['ids_in_list']} ids -> {rep['used']} usable "
        f"({sum(v for k, v in sk.items() if k.startswith('no_qa'))} skipped: no QA entry, "
        f"{sk.get('round1_dev_clip', 0)} left out: round-1 dev clips"
        + (f", {sk.get('no_features', 0)} without features" if sk.get("no_features") else "") + ")")
    say(f"      training on {rep['selected_for_training']} clips ({rep['selected_without_anchors']} of them have "
        f"questions but no anchors), {rep['eval_clips']} held-out clips for evaluation; "
        f"audio: {au['extracted_now']} extracted now ({au['seconds']} s)")
    return rep


def preflight_examiner(cfg: dict, run_dir: Path) -> None:
    e = cfg["examiner"]
    if e["backend"] == "local":
        import urllib.request
        try:
            urllib.request.urlopen(e["local"]["base_url"].rstrip("/") + "/models", timeout=5).read()
        except Exception:  # noqa: BLE001
            sys.exit(f"examiner.backend is local but no server answers at {e['local']['base_url']}.\n"
                     "The local examiner weights were removed from this box. To use one:\n"
                     "  hf download Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 --local-dir models/examiner-qwen3-30b-a3b-fp8\n"
                     "  GPUS=<free gpu> MAX_BATCH_TOKENS=32768 scripts/launch_examiner.sh\n"
                     "and train on the other GPU(s) (--gpus). Or use --examiner api.")
        say(f"examiner: local server at {e['local']['base_url']}")
        return
    import asyncio

    from rime_grpo.examiner.api_client import ApiExaminer, ExaminerError
    a = e["api"]
    clip = D.read_jsonl(run_dir / "train_clips.jsonl")[0]

    async def one():
        ex = ApiExaminer(model=a["model"], provider=a["provider"], prompt_version=a["prompt_version"],
                         cache=a["cache"], max_retries=2, timeout_s=a["timeout_s"], max_tokens=a["max_tokens"])
        try:
            await ex.score(f"{clip['language'].capitalize()} speech.", clip["questions"], clip["anchors"]["anchors"])
            return ex.stats.snapshot()
        finally:
            await ex.close()
    try:
        s = asyncio.run(one())
    except ExaminerError as err:
        sys.exit(f"examiner preflight failed: {err}\nCheck OPENROUTER_API_KEY in .env, the model "
                 f"({a['model']}) and the provider pin ({a['provider'] or 'none'}).")
    say(f"examiner: {a['model']} via OpenRouter ({'provider ' + a['provider'] if a['provider'] else 'any provider'}), "
        f"prompt {a['prompt_version']}, caching {'on' if a['cache'] else 'off'}; preflight call ok "
        f"({s['latency_p50_s']} s, ${s['cost_usd']:.5f})")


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


def launch(cfg: dict, run_dir: Path, resume_from: Path | None, stop_after: int = 0) -> int:
    gpus = cfg["hw"]["gpus"]
    world = len(gpus)
    aff = cfg["hw"]["cpu_affinity"]
    key = secrets.token_hex(16)
    port_base = 29600 + (os.getpid() % 300) * 10
    # local disk on purpose: a network volume may refuse Unix sockets, and socket paths are capped at ~108 characters
    sock = Path(f"/tmp/rime_comm_{os.getpid()}.sock")
    if sock.exists():
        sock.unlink()
    procs = []
    for r, gpu in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), RIME_GPU=str(gpu), RIME_COMM_KEY=key,
                   RIME_PORT_BASE=str(port_base), RIME_SOCK=str(sock), RIME_CPUS=aff[r] if aff else "", PYTHONUNBUFFERED="1",
                   RIME_STOP_AFTER_STEP=str(stop_after))
        cmd = [PY, "-m", "rime_grpo.train.loop", "--run-dir", str(run_dir), "--rank", str(r), "--world", str(world)]
        if resume_from:
            cmd += ["--resume-from", str(resume_from)]
        out = open(run_dir / f"stdout.rank{r}.log", "a")
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      start_new_session=True))
    say(f"started {world} trainer process(es) on GPU {', '.join(map(str, gpus))}; loading models (~1-2 min) ...")
    interrupts = {"n": 0}

    def on_int(_s, _f):
        interrupts["n"] += 1
        if interrupts["n"] == 1:
            say("\nCtrl-C: the current step will finish, then a checkpoint is written (Ctrl-C again to kill)")
            for p in procs:
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
        else:
            for p in procs:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
    old_int, old_term = signal.signal(signal.SIGINT, on_int), signal.signal(signal.SIGTERM, on_int)
    logs = ([run_dir / f"rank{r}.log" for r in range(world)] if cfg["log"]["verbose"] else [run_dir / "train.log"])
    offsets = {p: (p.stat().st_size if p.is_file() else 0) for p in logs}
    code = 0
    try:
        while True:
            follow(logs, offsets)
            states = [p.poll() for p in procs]
            bad = [(r, s) for r, s in enumerate(states) if s not in (None, 0)]
            if bad:
                code = bad[0][1] or 1
                time.sleep(2)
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
    if code:
        r = bad[0][0]
        say(f"\ntrainer process of GPU {gpus[r]} failed (exit {code}). Last lines of {run_dir.name}/rank{r}.log:")
        tail = (run_dir / f"rank{r}.log").read_text(errors="replace").splitlines()[-25:] \
            if (run_dir / f"rank{r}.log").is_file() else []
        if not any("Traceback" in x or "Error" in x for x in tail):
            tail = (run_dir / f"stdout.rank{r}.log").read_text(errors="replace").splitlines()[-25:]
        say("\n".join("  " + x for x in tail))
    return code


def summarize(run_dir: Path) -> None:
    rows = D.read_jsonl(run_dir / "train_log.jsonl") if (run_dir / "train_log.jsonl").is_file() else []
    if not rows:
        return
    steady = rows[1:] or rows
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    say(f"\nsummary of {run_dir.name}: {len(rows)} steps")
    say(f"  seconds per step: first {rows[0]['seconds']:.0f}, then mean {mean([r['seconds'] for r in steady]):.1f}")
    names = sorted({k for r in steady for k in r["phases"]}, key=lambda k: -mean([r["phases"].get(k, 0) for r in steady]))
    for k in names:
        say(f"    {k:16s} {mean([r['phases'].get(k, 0) for r in steady]):7.1f} s")
    n_gpu = len(rows[-1]["mem_gib"])
    for g in range(n_gpu):
        say(f"  GPU {g} peak memory: generating {max(r['mem_gib'][g]['generate'] for r in rows):.1f} GiB, "
            f"training {max(r['mem_gib'][g]['train'] for r in rows):.1f} GiB")
    ex = rows[-1]["examiner"]
    say(f"  examiner: ${ex['cost_usd_total']:.4f} so far, {sum(r['examiner']['calls'] for r in rows)} calls, "
        f"{sum(r['examiner']['retries'] for r in rows)} retries, {sum(r['examiner']['rate_limited'] for r in rows)} "
        f"rate-limited, {sum(r['failed_captions'] for r in rows)} captions not scored, "
        f"{100 * mean([r['examiner']['cached_share'] for r in rows]):.0f}% of input tokens from the cache")
    say(f"  rewards: first step {rows[0]['reward']}, last step {rows[-1]['reward']}")
    say(f"  dashboard: {run_dir.relative_to(ROOT)}/plots/dashboard.png    tensorboard --logdir {run_dir.relative_to(ROOT)}/tb")


def verify_check(run_dir: Path, cfg: dict) -> int:
    rows = D.read_jsonl(run_dir / "train_log.jsonl")
    evals = D.read_jsonl(run_dir / "eval_log.jsonl") if (run_dir / "eval_log.jsonl").is_file() else []
    log = (run_dir / "train.log").read_text(errors="replace")
    fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)  # noqa: E731
    lim = cfg["train"]["sync_check_max_abs"]
    checks = [
        ("3 steps logged (1, 2, 3)", [r["step"] for r in rows] == [1, 2, 3]),
        ("rewards, KL and loss finite", all(fin(r["reward"]) and fin(r["kl"]) and fin(r["policy_loss"]) for r in rows)),
        ("gradients non-zero", all(r["grad_norm"] > 0 for r in rows)),
        ("every caption scored (no examiner failures, no dropped groups)",
         all(r["failed_captions"] == 0 and r["dropped_groups"] == 0 for r in rows)),
        (f"weight sync check below {lim} on every step", all(r["sync_lp_abs_vs_policy"] <= lim for r in rows)),
        ("LoRA weights identical on all GPUs after every update", all(r["weights_checksum_spread"] < 1e-3 for r in rows)),
        ("both GPUs trained (tokens on each)", all(all(n > 0 for n in r["tokens_per_gpu"]) for r in rows)),
        ("stopped after step 2 and resumed from its checkpoint", "resumed from step_000002" in log),
        ("checkpoints step 2 and step 3 exist", all((run_dir / "ckpt" / f"step_{s:06d}" / "lora.pt").is_file() for s in (2, 3))),
        ("final adapter saved", (run_dir / "adapter_final" / "adapter_config.json").is_file()),
        ("held-out evaluation ran (start, step 2, end)", len(evals) >= 3 and all(fin(e["reward"]) for e in evals)),
        ("prompt cache used", rows[-1]["examiner"]["cached_share"] > 0.3 or cfg["examiner"]["backend"] != "api"
         or not cfg["examiner"]["api"]["cache"]),
        ("dashboard and TensorBoard written", (run_dir / "plots" / "dashboard.png").is_file()
         and any((run_dir / "tb").glob("events.*"))),
        ("rollout samples written", any((run_dir / "samples").glob("step_*.jsonl"))),
    ]
    say("\nself-test:")
    for name, ok in checks:
        say(f"  {'PASS' if ok else 'FAIL'}  {name}")
    ok = all(c for _, c in checks)
    say("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


def main() -> None:
    a = parse_args()
    overrides = list(a.set)
    resume_ckpt = None
    try:
        if a.resume:
            run_dir = find_resume(a.resume)
            saved = C.load_resolved(run_dir / "config.resolved.yaml")
            cfg = C.merge(C.defaults(), saved)
            for k, v in flags_of(a).items():
                if v is not None and k != "run_name":
                    C.set_key(cfg, k, str(v))
            for item in overrides:
                k, v = item.split("=", 1)
                C.set_key(cfg, k.strip(), v.strip())
            if a.gpus:
                cfg["hw"]["gpus"] = [int(x) for x in a.gpus.split(",")]
            C.validate(cfg)
            changes = C.diff(cfg, saved)
            bad = CK.unsafe_changes(changes)
            if bad:
                sys.exit("these settings cannot change when resuming (they change the model, the data or the batch):\n"
                         + "\n".join(f"  {k}: {o} -> {n}" for k, (o, n) in bad.items()))
            resume_ckpt = CK.latest(run_dir)
            if resume_ckpt is None:
                sys.exit(f"{run_dir.name} has no checkpoint to resume from")
            say(f"resuming {run_dir.relative_to(ROOT)} from {resume_ckpt.name}"
                + ("; changed: " + ", ".join(f"{k}={n}" for k, (o, n) in changes.items()) if changes else ""))
            C.save(cfg, run_dir / "config.resolved.yaml")
        else:
            flags = flags_of(a)
            if a.check:
                overrides = [f"{k}={v}" for k, v in CHECK_SET.items()] + overrides
            cfg = C.build(a.hw, a.config, overrides, flags)
            if a.gpus:
                cfg["hw"]["gpus"] = [int(x) for x in a.gpus.split(",")]
                if cfg["hw"]["cpu_affinity"] and len(cfg["hw"]["cpu_affinity"]) != len(cfg["hw"]["gpus"]):
                    cfg["hw"]["cpu_affinity"] = []
                C.validate(cfg)
            if a.show_config:
                show_config(cfg)
                return
            if not cfg["run_name"]:
                lim = cfg["data"]["limit"] or "all"
                cfg["run_name"] = f"{'check' if a.check else 'grpo'}_{cfg['data']['sample']}_{lim}_" \
                                  f"{datetime.now().strftime('%m%d_%H%M%S')}"
            run_dir = ROOT / "runs" / cfg["run_name"]
            if (run_dir / "train_log.jsonl").exists():
                sys.exit(f"runs/{cfg['run_name']} already has a training log: use --resume {cfg['run_name']} "
                         "or another --run-name")
            run_dir.mkdir(parents=True, exist_ok=True)
            C.save(cfg, run_dir / "config.resolved.yaml")
    except C.ConfigError as e:
        sys.exit(f"config error: {e}")

    say(f"run: {run_dir.relative_to(ROOT)}   hardware profile: {cfg['hw']['name']}, GPUs {cfg['hw']['gpus']}")
    changed = C.diff(cfg)
    if changed:
        say("settings changed from the defaults: " + ", ".join(f"{k}={v[1]}" for k, v in changed.items()
                                                                if k != "run_name" and not k.startswith("hw.")))
    if not a.resume:
        prepare_data(cfg, run_dir)
    if a.prepare_only:
        return
    n = len(D.read_jsonl(run_dir / "train_clips.jsonl"))
    t, world = cfg["train"], len(cfg["hw"]["gpus"])
    per_epoch = n // t["clips_per_step"]
    total = per_epoch * t["epochs"]
    total = min(total, t["max_steps"]) if t["max_steps"] else total
    say(f"plan: {total} optimizer steps ({per_epoch} per epoch x {t['epochs']} epoch(s)"
        + (f", capped at {t['max_steps']}" if t["max_steps"] else "") + f"), {t['clips_per_step']} clips per step = "
        f"{t['clips_per_step'] // world} per GPU x G={cfg['rollout']['G']} rollouts")
    if total == 0:
        sys.exit(f"{n} clips are fewer than one step of {t['clips_per_step']} clips: raise --limit or lower "
                 "train.clips_per_step")
    preflight_examiner(cfg, run_dir)

    if a.check and not a.resume:
        code = launch(cfg, run_dir, None, stop_after=2)
        if code == 0:
            say("\n--- self-test part 2: resume from the checkpoint of step 2 ---")
            code = launch(cfg, run_dir, CK.latest(run_dir))
        summarize(run_dir)
        sys.exit(code or verify_check(run_dir, cfg))
    code = launch(cfg, run_dir, resume_ckpt)
    summarize(run_dir)
    sys.exit(code)


if __name__ == "__main__":
    main()
