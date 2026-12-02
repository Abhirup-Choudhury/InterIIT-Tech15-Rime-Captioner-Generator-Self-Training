#!/usr/bin/env python
"""How much GPU memory does the captioner's vLLM engine hold, and how fast can it sleep and wake?

On a 48 GB card the rollout engine has to share the GPU with the PyTorch copy of the model that is being trained
(and, in some layouts, with the examiner). This measures the engine alone: memory when loaded with a given
`--util`, the KV cache it gets, time to sleep (level 1: weights to CPU RAM, KV cache dropped), memory while asleep,
time to wake, and the time of the first generate call after waking.

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I bench/policy_engine_sleep.py [--util 0.55]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.data import prompts as R1P  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402


def gpu_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                         capture_output=True, text=True, timeout=30).stdout
    return int(out.split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "moss_round1"))
    ap.add_argument("--util", type=float, default=0.55)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=8)
    a = ap.parse_args()
    import soundfile as sf
    from vllm import LLM, SamplingParams

    out_dir = ROOT / "runs" / "bench" / "policy_engine_sleep"
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="policy_engine_sleep", gpus=1)
    samples = [json.loads(line) for line in open(ROOT / "data" / "dummy" / "samples.jsonl", encoding="utf-8")][:a.prompts]
    system = R1P.system_prompt()
    prompts = []
    for s in samples:
        y, sr = sf.read(str(ROOT / s["wav"]), dtype="float32", always_2d=True)
        prompts.append({"prompt": R1P.chatml(system, s["prompt_user"]), "multi_modal_data": {"audio": (y.mean(axis=1), sr)}})
    sp = SamplingParams(n=a.group, temperature=0.8, top_p=0.95, top_k=50, max_tokens=1024, seed=7)

    before = gpu_mib()
    with timer.stage("load_model", util=a.util):
        llm = LLM(model=a.model, gpu_memory_utilization=a.util, max_model_len=8192, max_num_seqs=64,
                  limit_mm_per_prompt={"audio": 1}, seed=0, enable_prefix_caching=True, enable_sleep_mode=True,
                  trust_remote_code=True)   # the checkpoint's own configuration_moss_audio.py (config class only)
    res = {"util": a.util, "prompts": a.prompts, "group": a.group, "gpu_mib_before": before, "gpu_mib_loaded": gpu_mib()}

    def gen(tag):
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0
        res[f"generate_{tag}_s"] = round(dt, 2)
        res[f"generate_{tag}_tok_per_s"] = round(sum(len(c.token_ids) for o in outs for c in o.outputs) / dt)

    with timer.stage("generate_first"):
        gen("first")
    with timer.stage("generate_warm"):
        gen("warm")
    res["gpu_mib_after_generate"] = gpu_mib()
    for i in range(2):
        with timer.stage("sleep", cycle=i):
            t0 = time.perf_counter()
            llm.sleep(level=1)
            res[f"sleep_{i}_s"] = round(time.perf_counter() - t0, 2)
        time.sleep(1)
        res[f"gpu_mib_asleep_{i}"] = gpu_mib()
        with timer.stage("wake", cycle=i):
            t0 = time.perf_counter()
            llm.wake_up()
            res[f"wake_{i}_s"] = round(time.perf_counter() - t0, 2)
        with timer.stage("generate_after_wake", cycle=i):
            gen(f"after_wake_{i}")
    json.dump(res, open(out_dir / f"summary_util{a.util}.json", "w"), indent=1)
    print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main()
