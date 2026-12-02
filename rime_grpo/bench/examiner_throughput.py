#!/usr/bin/env python
"""How fast is the examiner, and how long would scoring one epoch take?

Workload: groups of G captions per clip, as in a GRPO step. The captions are the round-1 captions of the 16 dummy
clips, made unique by shuffling their sentences (no two requests share a caption). The 16 banks are turned into as
many distinct "clips" as needed by shuffling the question order, so a clip's question block is shared by its own G
captions only, exactly as in training. With --prime the first caption of each group is sent before the rest, so
that layouts with the questions before the caption can reuse the cached question block.

Each caption costs one ESR call (all questions) + one ECTR call ("caption_first", "tasks_first"), one call in total
("merged"), or K ESR calls + one ECTR call (--per-question).

For each concurrency level it records captions/s, calls/s, prompt and completion tokens/s, latency p50/p95 and peak
GPU memory, then extrapolates the examiner wall time for one epoch over the training pool at G = 4 and G = 8.

Needs the examiner server (scripts/launch_examiner.sh).
Run:  .venv/bin/python bench/examiner_throughput.py --label tp1 --group 8 [--layout caption_first] [--sleep-test]
"""
import argparse
import asyncio
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.examiner.client import Examiner  # noqa: E402
from rime_grpo.rewards.length import truncate_words  # noqa: E402
from rime_grpo.rewards.scorer import load_jsonl  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

DUMMY = ROOT / "data" / "dummy"
POOL = 21_886 - 472            # sample.txt clips with status done, minus the round-1 dev clips


def gpu_mem_mib() -> list[int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout
    return [int(x) for x in out.split()]


class GpuPeak:
    """Poll nvidia-smi in a thread and keep the peak memory per GPU."""
    def __init__(self, every_s=1.0):
        self.peak, self.every, self._stop = gpu_mem_mib(), every_s, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.every):
            self.peak = [max(a, b) for a, b in zip(self.peak, gpu_mem_mib())]

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def unique_caption(text: str, rng: random.Random) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    rng.shuffle(sents)
    return truncate_words(" ".join(sents), 300)


async def run_level(args, work, concurrency: int, per_question: bool) -> dict:
    """`work` is a list of groups; a group is (questions, anchors, [captions])."""
    ex = Examiner(base_url=args.base_url, model=args.model, max_concurrency=concurrency, use_cache=False,
                  layout=args.layout, sequential=args.sequential_calls)

    async def group(qs, an, caps):
        k = 1 if args.prime else 0
        if k:
            await ex.score(caps[0], qs, an, per_question=per_question)      # primes the prefix cache for this clip
        await asyncio.gather(*(ex.score(c, qs, an, per_question=per_question) for c in caps[k:]))

    n = sum(len(caps) for _, _, caps in work)
    t0 = time.perf_counter()
    with GpuPeak() as g:
        await asyncio.gather(*(group(*w) for w in work))
    wall = time.perf_counter() - t0
    s = ex.stats
    await ex.close()
    work = [None] * n
    return {"mode": "per_question" if per_question else "batched", "layout": args.layout, "group": args.group,
            "concurrency": concurrency, "captions": len(work),
            "wall_s": round(wall, 2), "captions_per_s": round(len(work) / wall, 2), "calls": s.calls,
            "calls_per_s": round(s.calls / wall, 1), "failures": s.failures,
            "prompt_tok_per_s": round(s.prompt_tokens / wall), "completion_tok_per_s": round(s.completion_tokens / wall),
            "prompt_tok_per_caption": round(s.prompt_tokens / len(work)),
            "completion_tok_per_caption": round(s.completion_tokens / len(work), 1),
            "cached_prompt_share": round(s.cached_prompt_tokens / max(s.prompt_tokens, 1), 3),
            **{k: v for k, v in s.as_dict().items() if k.startswith("latency")}, "gpu_peak_mib": g.peak}


def post(url: str, timeout=600) -> float:
    t0 = time.perf_counter()
    urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=timeout).read()
    return time.perf_counter() - t0


async def main_async(args):
    out_dir = ROOT / "runs" / "bench" / f"throughput_{args.label}_{args.layout}_g{args.group}"
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="examiner_throughput", gpus=args.gpus)
    samples = load_jsonl(DUMMY / "samples.jsonl")
    bank = {r["clip_id"]: r["questions"] for r in load_jsonl(DUMMY / "question_bank.jsonl")}
    anchors = {r["clip_id"]: r["anchors"] for r in load_jsonl(DUMMY / "anchors.jsonl")}

    def workload(n, seed):
        rng = random.Random(seed)
        groups = []
        for i in range(max(1, n // args.group)):
            s = samples[i % len(samples)]
            qs = list(bank[s["clip_id"]])
            rng.shuffle(qs)                                    # a distinct "clip": its question block is its own
            groups.append((qs, anchors[s["clip_id"]],
                           [unique_caption(s["round1_caption"], rng) for _ in range(args.group)]))
        return groups

    with timer.stage("warmup"):
        await run_level(args, workload(32, 0), 32, False)

    rows = []
    for mode, n in (("batched", args.captions), ("per_question", args.captions // 2)):
        if mode == "per_question" and args.skip_per_question:
            continue
        for i, c in enumerate(args.concurrency):
            with timer.stage(f"{mode} c={c}") as st:
                row = await run_level(args, workload(n, 1000 + 17 * i + (mode == "batched")), c, mode == "per_question")
                st.update(row)
            rows.append(row)
            print(json.dumps(row), flush=True)

    summary = {"label": args.label, "layout": args.layout, "group": args.group, "gpus": args.gpus, "rows": rows}
    for mode in ("batched", "per_question"):
        best = max((r for r in rows if r["mode"] == mode), key=lambda r: r["captions_per_s"], default=None)
        if best:
            summary[f"best_{mode}"] = best
            summary[f"epoch_hours_{mode}"] = round(POOL * args.group / best["captions_per_s"] / 3600, 2)

    if args.sleep_test:
        root = args.base_url.rsplit("/v1", 1)[0]
        before = gpu_mem_mib()
        t_sleep = post(f"{root}/sleep?level=1")
        time.sleep(2)
        asleep = gpu_mem_mib()
        t_wake = post(f"{root}/wake_up")
        t0 = time.perf_counter()
        await run_level(args, workload(8, 5), 8, False)
        summary["sleep"] = {"sleep_s": round(t_sleep, 2), "wake_s": round(t_wake, 2),
                            "first_requests_after_wake_s": round(time.perf_counter() - t0, 2),
                            "gpu_mib_awake": before, "gpu_mib_asleep": asleep}
        print("sleep test:", summary["sleep"])

    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(f"\n{'mode':13s} {'conc':>4s} {'capt/s':>7s} {'calls/s':>8s} {'prompt tok/s':>12s} {'out tok/s':>9s} "
          f"{'p50 s':>6s} {'p95 s':>6s} {'cached':>6s}  gpu peak MiB")
    for r in rows:
        print(f"{r['mode']:13s} {r['concurrency']:4d} {r['captions_per_s']:7.2f} {r['calls_per_s']:8.1f} "
              f"{r['prompt_tok_per_s']:12d} {r['completion_tok_per_s']:9d} {r['latency_p50_s']:6.2f} "
              f"{r['latency_p95_s']:6.2f} {r['cached_prompt_share']:6.2f}  {r['gpu_peak_mib']}")
    for mode in ("batched", "per_question"):
        if f"epoch_hours_{mode}" in summary:
            print(f"examiner time per epoch ({POOL} clips, G={args.group}, layout {args.layout}), {mode}: "
                  f"{summary[f'epoch_hours_{mode}']} hours")
    print(f"written: {out_dir.relative_to(ROOT)}/summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="examiner")
    ap.add_argument("--label", default="tp1")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--captions", type=int, default=256)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[16, 64, 128, 256])
    ap.add_argument("--skip-per-question", action="store_true")
    ap.add_argument("--layout", default="caption_first", choices=["caption_first", "tasks_first", "merged"])
    ap.add_argument("--group", type=int, default=8, help="captions per clip (G)")
    ap.add_argument("--prime", action="store_true", help="score one caption per clip before the others")
    ap.add_argument("--sequential-calls", action="store_true", help="send ECTR after ESR (shared caption prefix)")
    ap.add_argument("--sleep-test", action="store_true")
    asyncio.run(main_async(ap.parse_args()))
