#!/usr/bin/env python
"""Gate before the dual-GPU int8 benchmark: bf16 policy vs Qwen-backbone-in-LLM.int8 policy on one GPU.

No vLLM, no examiner. Uses the first --clips training clips of runs/sample64_g8 (same prompt and audio as the run)
with the clip's golden description (dataset/pipeline.sqlite) as completion, repeated G times (realistic lengths).

Reports, for both models:
  weight memory after loading; peak memory of the reference pass and of the policy fwd+bwd; seconds per clip
  NaN / inf check of audio features and log-probs
and the log-prob gaps that the loop's sync check will see (completion tokens, nats):
  int8 trainer vs bf16              = the gap with RIME_INT8_PUSH=cpu_bf16 (vLLM runs the original bf16 weights)
  int8 trainer vs bf16(dequant(int8)) = the gap with RIME_INT8_PUSH=dequant (vLLM runs the dequantized weights)
plus: same names/order of the vLLM push as moss_policy.iter_merged_weights; dequant(int8) vs quant->dequant(bf16).

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/int8_backbone_check.py [--clips 4] [--G 8]
"""
import argparse
import gc
import json
import sqlite3
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from rime_grpo.train import moss_policy as MP  # noqa: E402
from rime_grpo.train import moss_policy_int8 as MQ  # noqa: E402
from rime_grpo.train.loop import chatml  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

GIB = 2 ** 30


def clips_and_texts(n: int):
    run = ROOT / "runs" / "sample64_g8"
    system = (run / "system_prompt.txt").read_text(encoding="utf-8")
    rows = [json.loads(x) for x in open(run / "train_clips.jsonl", encoding="utf-8")]
    pipe = sqlite3.connect(f"file:{ROOT / 'dataset' / 'pipeline.sqlite'}?mode=ro", uri=True)
    out = []
    for c in rows:
        r = pipe.execute("select description from status where clip_id = ?", (c["clip_id"],)).fetchone()
        if r and r[0]:
            out.append((c, r[0].strip()))
        if len(out) == n:
            break
    return system, out


def encode(proc, system, items, G, dev):
    tok = proc._base_tokenizer
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    enc = []
    for c, text in items:
        y, _sr = sf.read(str(ROOT / c["wav"]), dtype="float32", always_2d=True)
        inp = proc(text=chatml(system, c["prompt_user"]), audios=[y.mean(axis=1)], return_tensors="pt")
        comp = tok(text, add_special_tokens=False)["input_ids"] + [im_end]
        enc.append((inp["input_ids"][0], inp["audio_data"].to(dev, torch.bfloat16),
                    inp["audio_data_seqlens"].to(dev), [comp] * G))
    return enc


def run_model(name, model, core, proc, enc, dev, head_chunk=1024):
    """Reference pass (adapter off) and policy fwd+bwd per clip. Returns stats and the reference log-probs."""
    torch.cuda.synchronize()
    st = {"model": name, "weights_gib": round(torch.cuda.memory_allocated() / GIB, 2)}
    with torch.no_grad():
        ae, _ = core.get_audio_features(enc[0][1], enc[0][2])
        st["audio_features_finite"] = bool(torch.isfinite(ae).all())
    lps, t_ref, t_pol = [], [], []
    torch.cuda.reset_peak_memory_stats()
    for pids, ad, sl, comps in enc:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(), model.disable_adapter():
            lp, m, _ = MP.packed_logprobs(core, proc, pids, comps, ad, sl, dev, head_chunk=head_chunk)
        torch.cuda.synchronize(); t_ref.append(time.perf_counter() - t0)
        lps.append(lp[m].float().cpu())
    st["ref_peak_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
    torch.cuda.reset_peak_memory_stats()
    for pids, ad, sl, comps in enc:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        lp, m, handles = MP.packed_logprobs(core, proc, pids, comps, ad, sl, dev, keep_hooks=True,
                                            head_chunk=head_chunk, head_ckpt=True)
        (-(lp * m).sum() / m.sum()).backward()
        for h in handles:
            h.remove()
        torch.cuda.synchronize(); t_pol.append(time.perf_counter() - t0)
    grads = torch.cat([p.grad.detach().float().reshape(-1).cpu() for p in model.parameters()
                       if p.requires_grad and p.grad is not None])
    model.zero_grad(set_to_none=True)
    st["train_peak_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
    st["logp_finite"] = all(bool(torch.isfinite(x).all()) for x in lps)
    st["ref_s_per_clip"] = round(statistics.fmean(t_ref[1:] or t_ref), 2)      # first clip = warm-up
    st["fwd_bwd_s_per_clip"] = round(statistics.fmean(t_pol[1:] or t_pol), 2)
    st["tokens_per_clip"] = int(enc[0][0].numel() + sum(len(c) for c in enc[0][3]))
    return st, lps, grads


def gap(a, b) -> dict:
    d = torch.cat([(x - y).abs() for x, y in zip(a, b)])
    return {"mean": round(float(d.mean()), 4), "p99": round(float(d.quantile(0.99)), 4), "max": round(float(d.max()), 4)}


@torch.no_grad()
def quant_dequant_inplace(core) -> int:
    """Replace each Qwen decoder linear weight with dequant(quant_int8(W)): what vLLM gets with push=dequant."""
    import bitsandbytes.functional as F
    n = 0
    for name, mod in core.named_modules():
        if name.startswith(MQ.LLM_LAYER_PREFIX) and hasattr(mod, "base_layer") and isinstance(mod.base_layer, torch.nn.Linear):
            w = mod.base_layer.weight
            cb, scb, _ = F.int8_vectorwise_quant(w.data.half())
            w.data.copy_(F.int8_vectorwise_dequant(cb, scb).to(w.dtype))
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--G", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    model_dir = str(ROOT / "models" / "moss_round1")
    targets = MP.TARGETS["llm"]
    timer = PhaseTimer(ROOT / "runs" / "int8_check", script="int8_backbone_check", gpus=1)
    system, items = clips_and_texts(a.clips)
    report = {"clips": [c["clip_id"] for c, _ in items], "G": a.G, "int8": MQ.settings()}
    import bitsandbytes
    report["bitsandbytes"] = bitsandbytes.__version__

    # bf16 (the pipeline's model)
    with timer.stage("bf16") as st:
        torch.manual_seed(0)
        t0 = time.perf_counter()
        model, core, proc, _ = MP.load_policy(model_dir, dev, targets=targets, grad_ckpt="all")
        load_s = time.perf_counter() - t0
        enc = encode(proc, system, items, a.G, dev)
        s_bf16, lp_bf16, g_bf16 = run_model("bf16", model, core, proc, enc, dev)
        s_bf16["load_s"] = round(load_s, 1)
        names_bf16 = [n for n, _ in MP.iter_merged_weights(core)]
        report["quant_dequant_modules"] = quant_dequant_inplace(core)
        with torch.no_grad(), model.disable_adapter():
            lp_dq = []
            for pids, ad, sl, comps in enc:
                lp, m, _ = MP.packed_logprobs(core, proc, pids, comps, ad, sl, dev)
                lp_dq.append(lp[m].float().cpu())
        w_qd = core.language_model.layers[10].mlp.down_proj.base_layer.weight.detach().float().cpu()
        st.update(s_bf16)
    print(json.dumps(s_bf16), flush=True)
    del model, core, enc
    gc.collect(); torch.cuda.empty_cache()

    # int8 Qwen backbone
    with timer.stage("int8") as st:
        torch.manual_seed(0)
        t0 = time.perf_counter()
        model, core, proc, _ = MQ.load_policy_int8(model_dir, dev, targets=targets, grad_ckpt="all")
        load_s = time.perf_counter() - t0
        report["int8_modules"] = len(MQ.int8_module_names(core))
        enc = encode(proc, system, items, a.G, dev)
        s_int8, lp_int8, g_int8 = run_model("int8", model, core, proc, enc, dev)
        s_int8["load_s"] = round(load_s, 1)
        pushed = list(MQ.iter_merged_weights_int8(core, "dequant"))
        report["push_names_match"] = [n for n, _ in pushed] == names_bf16
        report["push_dtypes"] = sorted({str(t.dtype) for _, t in pushed})
        w_push = dict(pushed)["language_model.layers.10.mlp.down_proj.weight"].float().cpu()
        report["push_vs_quant_dequant_max_abs"] = float((w_push - w_qd).abs().max())
        del pushed
        st.update(s_int8)
    print(json.dumps(s_int8), flush=True)

    report["bf16"], report["int8"] = s_bf16, s_int8
    report["gap_int8_vs_bf16 (push cpu_bf16)"] = gap(lp_int8, lp_bf16)
    report["gap_int8_vs_dequant_bf16 (push dequant)"] = gap(lp_int8, lp_dq)
    report["gap_dequant_bf16_vs_bf16 (weight rounding alone)"] = gap(lp_dq, lp_bf16)
    report["lora_grad_cosine_int8_vs_bf16"] = round(float(torch.nn.functional.cosine_similarity(g_int8, g_bf16, dim=0)), 4)
    report["lora_grad_norm_ratio_int8_over_bf16"] = round(float(g_int8.norm() / g_bf16.norm()), 4)
    report["mean_logp_bf16"] = round(float(torch.cat(lp_bf16).mean()), 4)
    report["mean_logp_int8"] = round(float(torch.cat(lp_int8).mean()), 4)
    out = ROOT / "runs" / "int8_check" / "report.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    ok = (report["int8_modules"] == MQ.EXPECTED_INT8 and report["push_names_match"] and s_int8["logp_finite"]
          and s_int8["audio_features_finite"])
    print("GATE", "PASSED" if ok else "FAILED", "->", out.relative_to(ROOT))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
