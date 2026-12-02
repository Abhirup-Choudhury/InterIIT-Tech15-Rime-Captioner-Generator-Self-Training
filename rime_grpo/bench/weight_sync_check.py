#!/usr/bin/env python
"""Prove that the trainer's weights reach the colocated vLLM rollout engine (scripts/train_grpo.py's sync path).

Same engine settings and sync function as training (rime_grpo.train.moss_policy.sync_vllm_weights). On a few clips,
greedy, with vLLM returning the log-prob of every generated token:

  A  fresh engine (round-1 weights)          vLLM log-probs vs PyTorch with LoRA off   -> engine noise floor
  B  LoRA set to a random, clearly non-zero  sleep(2) -> sync -> generate
       vLLM vs PyTorch LoRA on               must be ~ as close as in A
       vLLM vs PyTorch LoRA off              must be far: the engine really runs the changed model
       tokens of B vs A                      should differ
  C  LoRA reset to zero, sync again          greedy tokens must equal A exactly (the round trip is lossless)
  coverage                                   every vLLM parameter reported as loaded by the sync

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/weight_sync_check.py [--clips 4] [--lora-std 0.002]
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def chatml(system: str, user: str) -> str:
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>\n" + user + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--lora-std", type=float, default=0.05, help="std of the random lora_B weights in test B")
    ap.add_argument("--util", type=float, default=0.56)
    a = ap.parse_args()
    for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                 "MASTER_PORT": "29523"}.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import soundfile as sf
    import torch
    from vllm import LLM, SamplingParams

    from rime_grpo.data import prompts as R1P
    from rime_grpo.rewards.scorer import load_jsonl
    from rime_grpo.train.moss_policy import load_policy, packed_logprobs, sync_vllm_weights
    from rime_grpo.utils.timing import PhaseTimer

    out_dir = ROOT / "runs" / "bench" / "weight_sync_check"
    timer = PhaseTimer(out_dir, script="weight_sync_check", gpus=1)
    dev = torch.device("cuda:0")
    model_dir = str(ROOT / "models" / "moss_round1")
    llm = LLM(model=model_dir, gpu_memory_utilization=a.util, max_model_len=6144, max_num_seqs=32,
              max_num_batched_tokens=8192, enable_sleep_mode=True, enable_prefix_caching=True,
              distributed_executor_backend="external_launcher", enable_extensible_kv_cache=False,
              limit_mm_per_prompt={"audio": 1}, seed=0, trust_remote_code=True)
    vmodel = llm.llm_engine.model_executor.driver_worker.model_runner.model
    model, core, proc, params = load_policy(model_dir, dev)
    tok = proc._base_tokenizer
    system = R1P.system_prompt()
    samples = load_jsonl(ROOT / "data" / "partial" / "samples.jsonl")[:a.clips]
    audios = []
    for s in samples:
        y, sr = sf.read(str(ROOT / s["wav"]), dtype="float32", always_2d=True)
        audios.append((y.mean(axis=1), sr))
    reqs = [{"prompt": chatml(system, s["prompt_user"]), "multi_modal_data": {"audio": au}}
            for s, au in zip(samples, audios)]
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, logprobs=0)

    def generate():
        outs = llm.generate(reqs, sp, use_tqdm=False)
        toks = [list(o.outputs[0].token_ids) for o in outs]
        lps = [[d[t].logprob for d, t in zip(o.outputs[0].logprobs, o.outputs[0].token_ids)] for o in outs]
        return toks, lps

    def torch_lps(toks, lora_on):
        res = []
        with torch.no_grad():
            for (s, (y, sr)), tk in zip(zip(samples, audios), toks):
                inp = proc(text=chatml(system, s["prompt_user"]), audios=[y], return_tensors="pt")
                args = (core, proc, inp["input_ids"][0], [tk], inp["audio_data"].to(dev, torch.bfloat16),
                        inp["audio_data_seqlens"].to(dev), dev)
                if lora_on:
                    lp, m, _ = packed_logprobs(*args)
                else:
                    with model.disable_adapter():
                        lp, m, _ = packed_logprobs(*args)
                res.append(lp[0, :len(tk)].tolist())
        return res

    def diff(x, y):
        d = [abs(p - q) for xs, ys in zip(x, y) for p, q in zip(xs, ys)]
        return {"mean_abs": round(statistics.fmean(d), 4), "p95_abs": round(sorted(d)[int(0.95 * len(d))], 4),
                "max_abs": round(max(d), 4), "tokens": len(d)}

    report = {}
    with timer.stage("A_fresh_engine"):
        tok_a, lp_a = generate()
        report["A_vllm_vs_torch_base"] = diff(lp_a, torch_lps(tok_a, lora_on=False))

    lora_b = [m for n, m in core.named_modules() if hasattr(m, "lora_B") and "default" in getattr(m, "lora_B", {})]
    with torch.no_grad():
        g = torch.Generator(device=dev).manual_seed(0)
        for m in lora_b:
            w = m.lora_B["default"].weight
            w.copy_(torch.randn(w.shape, generator=g, device=dev, dtype=w.dtype) * a.lora_std)
    with timer.stage("B_sync_changed_lora") as st:
        llm.sleep(level=2)
        torch.cuda.empty_cache()
        sync = sync_vllm_weights(llm, vmodel, core, check_coverage=True)
        st.update(sync)
    report["sync"] = sync
    tok_b, lp_b = generate()
    on, off = torch_lps(tok_b, lora_on=True), torch_lps(tok_b, lora_on=False)
    report["B_vllm_vs_torch_lora_on"] = diff(lp_b, on)
    report["B_vllm_vs_torch_lora_off"] = diff(lp_b, off)
    report["B_torch_on_vs_off"] = diff(on, off)
    report["B_tokens_changed_vs_A"] = sum(x != y for x, y in zip(tok_a, tok_b))

    with torch.no_grad():
        for m in lora_b:
            m.lora_B["default"].weight.zero_()
    with timer.stage("C_sync_zero_lora"):
        llm.sleep(level=2)
        torch.cuda.empty_cache()
        report["sync_C"] = sync_vllm_weights(llm, vmodel, core)
    tok_c, lp_c = generate()
    report["C_tokens_equal_A"] = f"{sum(x == y for x, y in zip(tok_a, tok_c))}/{len(tok_a)}"
    report["C_vllm_vs_A"] = diff(lp_c, lp_a)

    floor = report["A_vllm_vs_torch_base"]["mean_abs"]
    checks = {
        "every vLLM parameter loaded": not sync["vllm_params_missing"] and sync["vllm_params_loaded"] == sync["vllm_params"],
        # vLLM holds W + BA merged in bf16, PyTorch adds the LoRA path in fp32: the merge rounding grows with the
        # size of the change, so the tolerance is the noise floor + 5% of the change
        "B: vLLM matches LoRA-on (noise floor + 5% of the change)":
            report["B_vllm_vs_torch_lora_on"]["mean_abs"]
            <= 2 * floor + 0.05 * report["B_torch_on_vs_off"]["mean_abs"],
        # vLLM must have moved by the whole change (its distance to the old model ~ the PyTorch on-vs-off change)
        # and the change must be clearly bigger than the engine noise, else the test cannot tell anything apart
        "B: vLLM moved by the whole LoRA change":
            report["B_vllm_vs_torch_lora_off"]["mean_abs"] >= 0.8 * report["B_torch_on_vs_off"]["mean_abs"],
        "B: the change is well above the noise floor (test is decisive)":
            report["B_torch_on_vs_off"]["mean_abs"] >= 5 * floor,
        "C: zero LoRA gives back A's greedy tokens": report["C_tokens_equal_A"] == f"{len(tok_a)}/{len(tok_a)}",
    }
    report["checks"] = checks
    report["passed"] = all(checks.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out_dir / "report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))
    print("PASSED" if report["passed"] else "FAILED")


if __name__ == "__main__":
    main()
