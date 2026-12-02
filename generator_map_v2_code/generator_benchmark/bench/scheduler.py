"""Run many generation workers at once on one GPU.

One worker = one (model, shard). Autoregressive TTS keeps a big GPU mostly idle (small kernels, waiting on Python), so several
workers at the same time give close to a linear speed-up until the card or its memory is full. A worker is started whenever its
memory fits in the budget. A crashed worker is restarted (it resumes: finished samples are skipped)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import extras
from .envs import python_for
from .paths import MODELS, ROOT

# GB of GPU memory one worker needs: measured peak allocated + ~1.5 GB for the CUDA context and the allocator cache
GB = {"indic-parler-tts": 5.5, "indic-parler-tts-ft": 5.5, "indic-parler-tts-voices": 5.5, "maya2": 11, "qwen3-tts": 6, "qwen3-tts-voicedesign": 6, "svara": 8.5, "indic-speak": 8.5,
      "voxcpm2": 8, "qwen2.5-omni-3b": 12, "oracle": 1, "dummy": 1}
SLOW_FIRST = ["svara", "indic-speak", "qwen2.5-omni-3b", "qwen3-tts-voicedesign", "qwen3-tts", "indic-parler-tts", "voxcpm2", "maya2"]
_print = threading.Lock()


def say(msg: str) -> None:
    with _print:
        print(msg, flush=True)


class Job:
    def __init__(self, model, shard, n_shards, cmd, log, gb):
        self.model, self.shard, self.n, self.cmd, self.log, self.gb = model, shard, n_shards, cmd, log, gb
        self.tag = f"{model}#{shard + 1}/{n_shards}"
        self.status, self.attempts, self.proc, self.thread = "waiting", 0, None, None


def build_jobs(models, items_json, k, run_root: Path, args, shards: int) -> list[Job]:
    jobs = []
    for m in sorted(models, key=lambda x: SLOW_FIRST.index(x) if x in SLOW_FIRST else 99):
        py, _ = python_for(m)
        for s in range(shards):
            cmd = [py, "-m", "bench.worker", "--model", m, "--items", str(items_json), "--k", str(k), "--out-dir", str(run_root / m),
                   "--seed", str(args.seed), "--attempts", str(args.attempts), "--sample-timeout", str(args.sample_timeout),
                   "--shard", f"{s}/{shards}"] + (["--retry-failed"] if args.retry_failed else [])
            jobs.append(Job(m, s, shards, cmd, run_root / m / "logs" / f"generate.shard{s}.log", GB.get(m, 10)))
    return jobs


def _run(job: Job, retries: int, env: dict, quiet: bool) -> None:
    job.log.parent.mkdir(parents=True, exist_ok=True)
    while True:
        job.attempts += 1
        job.status = "running"
        t_att = time.time()
        say(f"[{time.strftime('%H:%M:%S')}] START {job.tag} (attempt {job.attempts}/{retries + 1}, needs {job.gb} GB)   log: {job.log}")
        with open(job.log, "a", encoding="utf-8") as fh:
            job.proc = subprocess.Popen(job.cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in job.proc.stdout:
                fh.write(line)
                fh.flush()
                # console: one line per item (batch lines / per-sample lines at k=1), plus every problem
                if "[batch |" in line or " k=1/" in line or "!" in line or "FAIL" in line or "finished" in line or "loaded in" in line \
                        or "Error" in line:
                    say(f"    {job.tag:34} {line.rstrip()[:230]}")
        rc = job.proc.wait()
        extras.ledger_add(job.log.parents[2], "generate", job.model, t_att, time.time(), f"shard {job.shard + 1}/{job.n} exit {rc}")
        if rc == 0:
            job.status = "ok"
            say(f"[{time.strftime('%H:%M:%S')}] DONE  {job.tag}")
            return
        say(f"[{time.strftime('%H:%M:%S')}] EXIT {rc} {job.tag}" + ("  (crash / out of memory?)" if rc != 130 else ""))
        if rc == 130 or job.attempts > retries:
            job.status = "FAILED"
            return
        time.sleep(10)


def run_all(jobs: list[Job], budget_gb: float, max_workers: int, retries: int, quiet: bool = True) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
           "HF_HUB_CACHE": str(MODELS / "_hf_cache"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}   # 192 cores: do not let every worker take them all
    pending, running = list(jobs), []
    t0 = time.time()
    try:
        while pending or running:
            running = [j for j in running if j.thread.is_alive()]
            used = sum(j.gb for j in running)
            for j in list(pending):
                if len(running) < max_workers and used + j.gb <= budget_gb:
                    j.thread = threading.Thread(target=_run, args=(j, retries, env, quiet), daemon=True)
                    j.thread.start()
                    running.append(j)
                    pending.remove(j)
                    used += j.gb
            if int(time.time() - t0) % 300 < 2:
                say(f"[{time.strftime('%H:%M:%S')}] status: {len(running)} running ({used:.0f}/{budget_gb:.0f} GB), {len(pending)} waiting, "
                    f"{sum(j.status == 'ok' for j in jobs)} done, {sum(j.status == 'FAILED' for j in jobs)} failed")
            time.sleep(2)
    except KeyboardInterrupt:
        for j in running:
            if j.proc and j.proc.poll() is None:
                j.proc.terminate()
        raise


def merge_reports(out_dir: Path) -> dict:
    """generation_report.shardX.json -> generation_report.json (the file summary.py reads)."""
    parts = [json.loads(p.read_text()) for p in sorted(out_dir.glob("generation_report.shard*.json"))]
    if not parts:
        return {}
    tot = {k: sum(p.get(k, 0) for p in parts) for k in ("items", "expected", "ok", "skipped", "failed", "audio_s", "gen_s", "n")}
    rep = dict(model=parts[0]["model"], k=parts[0]["k"], **tot, shards=len(parts), rtf=round(tot["gen_s"] / tot["audio_s"], 3) if tot["audio_s"] else None,
               wall_s=round(max(p["wall_s"] for p in parts), 1), worker_seconds=round(sum(p["wall_s"] for p in parts), 1), gpu=parts[0]["gpu"],
               placeholders=sum(1 for _ in out_dir.glob("*/*.failed")), finished=max(p["finished"] for p in parts))
    (out_dir / "generation_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep
