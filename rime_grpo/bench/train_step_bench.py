#!/usr/bin/env python
"""G = 4 vs G = 8, part 3: time and memory of the GRPO *training* step on the plain-PyTorch MOSS model + LoRA.

Uses the real rollouts from bench/rollout_generate.py (runs/bench/rollouts/rollouts.jsonl) and the exact round-1
prompt, so sequence lengths are the real ones (~3,700 prompt + ~570 completion tokens). Per clip and G it runs
what one GRPO update needs:

  reference forward   no grad, LoRA disabled (the reference policy = round-1 model)   -> ref log-probs for the KL
  policy fwd + bwd    LoRA enabled, gradient checkpointing                            -> GRPO loss, gradients
  optimizer step      AdamW on the LoRA parameters only

The "old" log-probs of the clipped ratio are not a separate pass: with one update per batch (TRL num_iterations=1)
they equal the current log-probs, detached.

Memory: only the LoRA parameters get gradients and AdamW state. Base weights are bf16 and frozen, and the reference
model is the same weights with the adapter switched off, so there is no second copy.

Two implementation details that matter for correctness and memory:
  - logits are computed only at completion positions (the full-sequence lm_head would be 4.3k x 152k per sequence)
  - MOSS injects DeepStack audio features with forward hooks on the first LLM layers and removes them as soon as
    forward returns. With gradient checkpointing the layers are re-run during backward, so the hooks must stay
    registered until backward is done, otherwise the recomputed activations differ from the forward ones and the
    gradients are silently wrong. This script keeps them registered through backward.

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/train_step_bench.py [--clips 4] [--groups 4 8] [--micro 1 2]
"""
import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "MOSS-Audio"))

from rime_grpo.data import prompts as R1P  # noqa: E402
from rime_grpo.train import moss_compat  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

LLM_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
AUDIO_TARGETS = r"|.*audio_adapter\..*(fc|proj|linear|gate|up|down)\w*|.*deepstack_audio_merger_list\.\d+\.\w+"


def chatml(system: str, user: str) -> str:
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>\n" + user + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "moss_round1"))
    ap.add_argument("--rollouts", default=str(ROOT / "runs" / "bench" / "rollouts" / "rollouts.jsonl"))
    ap.add_argument("--clips", type=int, default=4, help="clips timed per config (step time is scaled to 16)")
    ap.add_argument("--groups", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--micro", type=int, nargs="+", default=[1, 2],
                    help="sequences per forward/backward; 0 = shared prompt: the prompt once + all G completions "
                         "packed in one sequence (each completion attends to the prompt and to itself only)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--audio-lora", action="store_true", help="also put LoRA on audio_adapter + deepstack mergers")
    ap.add_argument("--beta", type=float, default=0.06)
    ap.add_argument("--label", default="train_step")
    ap.add_argument("--parity-only", action="store_true")
    a = ap.parse_args()

    import soundfile as sf
    import torch
    from peft import LoraConfig, get_peft_model
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor

    out_dir = ROOT / "runs" / "bench" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="train_step_bench", gpus=1)
    dev = torch.device("cuda:0")

    with timer.stage("load_model"):
        model = MossAudioModel.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
        moss_compat.apply(model)
        proc = MossAudioProcessor.from_pretrained(a.model, enable_time_marker=True)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = LLM_TARGETS + (AUDIO_TARGETS if a.audio_lora else "")
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=targets, bias="none"))
    core = model.base_model.model            # the MossAudioModel with LoRA layers injected
    # checkpointing only runs in train mode (from_pretrained returns eval), but the audio encoder has dropout 0.1,
    # which would make the policy pass differ from the reference pass and add noise to the GRPO ratio
    model.train()
    core.audio_encoder.eval()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params)
    for p in lora_params:                    # LoRA weights + AdamW state in fp32
        p.data = p.data.float()
    opt = torch.optim.AdamW(lora_params, lr=1e-6, weight_decay=0.1)
    torch.cuda.synchronize()
    mem_weights = torch.cuda.memory_allocated() / 2**30
    print(f"LoRA r={a.rank} on {'LLM + audio' if a.audio_lora else 'LLM'}: {n_lora / 1e6:.1f}M trainable "
          f"params; allocated after load {mem_weights:.1f} GiB", flush=True)

    tok = proc._base_tokenizer
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    system = R1P.system_prompt()
    samples = {json.loads(l)["clip_id"]: json.loads(l) for l in open(ROOT / "data" / "dummy" / "samples.jsonl")}
    rolls = defaultdict(list)
    for line in open(a.rollouts, encoding="utf-8"):
        r = json.loads(line)
        rolls[r["clip_id"]].append(r["text"])
    clips = list(samples)[:a.clips]

    def encode(cid):
        s = samples[cid]
        y, sr = sf.read(str(ROOT / s["wav"]), dtype="float32", always_2d=True)
        inp = proc(text=chatml(system, s["prompt_user"]), audios=[y.mean(axis=1)], return_tensors="pt")
        return inp

    def seq_logprobs(input_ids, audio_data, seqlens, comp_start, comp_len, keep_hooks):
        """Log-probs of completion tokens. Returns (logp [B, Lc], mask [B, Lc], hook handles)."""
        emb = core.get_input_embeddings()(input_ids)
        audio_mask = input_ids == proc.audio_token_id
        ae, deep = core.get_audio_features(audio_data, seqlens)
        ae = core.audio_adapter(ae)
        emb = emb.clone()
        emb.masked_scatter_(audio_mask.unsqueeze(-1).expand_as(emb), ae.to(emb.dtype))
        ds = [core.deepstack_audio_merger_list[i](x) for i, x in enumerate(deep[:len(core.deepstack_audio_merger_list)])]
        handles = core._register_llm_deepstack_hooks(audio_mask, ds)
        try:
            attn = (input_ids != tok.pad_token_id).long() if input_ids.shape[0] > 1 else None
            h = core.language_model(inputs_embeds=emb, attention_mask=attn, use_cache=False).last_hidden_state
        finally:
            if not keep_hooks:
                for x in handles:
                    x.remove()
                handles = []
        lc = int(max(comp_len))
        idx = torch.arange(lc, device=dev)
        pos = (comp_start - 1).unsqueeze(1) + idx.unsqueeze(0)              # hidden at t predicts token t+1
        mask = idx.unsqueeze(0) < comp_len.unsqueeze(1)
        pos = pos.clamp(max=input_ids.shape[1] - 2)
        hs = torch.gather(h, 1, pos.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        tgt = torch.gather(input_ids, 1, pos + 1)
        logits = core.lm_head(hs).float()
        logp = torch.gather(torch.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
        return logp, mask, handles

    def packed_logprobs(prompt_ids, comps, audio_data, seqlens, keep_hooks):
        """Prompt once + G completions in one row. Exact: every completion sees the prompt and itself, with the
        position ids it would have alone, so the log-probs equal the unpacked ones (up to kernel rounding).
        Returns (logp [G, Lmax], mask [G, Lmax], hook handles)."""
        P = len(prompt_ids)
        ids = torch.cat([prompt_ids] + [torch.tensor(c) for c in comps]).unsqueeze(0).to(dev)
        seg = torch.cat([torch.full((P,), -1)] + [torch.full((len(c),), k) for k, c in enumerate(comps)]).to(dev)
        pos = torch.cat([torch.arange(P)] + [torch.arange(P, P + len(c)) for c in comps]).unsqueeze(0).to(dev)
        T = ids.shape[1]
        ar = torch.arange(T, device=dev)
        allowed = (ar[None, :] <= ar[:, None]) & ((seg[None, :] == -1) | (seg[None, :] == seg[:, None]))
        emb = core.get_input_embeddings()(ids)
        audio_mask = ids == proc.audio_token_id
        ae, deep = core.get_audio_features(audio_data, seqlens)
        ae = core.audio_adapter(ae)
        emb = emb.clone()
        emb.masked_scatter_(audio_mask.unsqueeze(-1).expand_as(emb), ae.to(emb.dtype))
        ds = [core.deepstack_audio_merger_list[i](x) for i, x in enumerate(deep[:len(core.deepstack_audio_merger_list)])]
        handles = core._register_llm_deepstack_hooks(audio_mask, ds)
        try:
            h = core.language_model(inputs_embeds=emb, attention_mask=allowed[None, None], position_ids=pos,
                                    use_cache=False).last_hidden_state[0]
        finally:
            if not keep_hooks:
                for x in handles:
                    x.remove()
                handles = []
        lmax = max(len(c) for c in comps)
        pred = torch.full((len(comps), lmax), P - 1, dtype=torch.long)
        tgt = torch.zeros((len(comps), lmax), dtype=torch.long)
        mask = torch.zeros((len(comps), lmax), dtype=torch.bool)
        o = P
        for k, c in enumerate(comps):
            L = len(c)
            pred[k, 1:L] = torch.arange(o, o + L - 1)            # first token is predicted by the last prompt token
            tgt[k, :L] = torch.tensor(c)
            mask[k, :L] = True
            o += L
        pred, tgt, mask = pred.to(dev), tgt.to(dev), mask.to(dev)
        logits = core.lm_head(h[pred]).float()
        logp = torch.gather(torch.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
        return logp, mask, handles

    # exactness check of the packed layout against one-sequence-per-completion, on the first clip
    with torch.no_grad():
        inp = encode(clips[0])
        pids = inp["input_ids"][0]
        cc = [tok.encode(t, add_special_tokens=False) + [im_end] for t in rolls[clips[0]][:2]]
        ad1 = inp["audio_data"].to(dev, torch.bfloat16)
        sl1 = inp["audio_data_seqlens"].to(dev)
        lp_p, m_p, _ = packed_logprobs(pids, cc, ad1, sl1, keep_hooks=False)
        diffs = []
        for k, c in enumerate(cc):
            ids1 = torch.cat([pids, torch.tensor(c)]).unsqueeze(0).to(dev)
            lp_u, _, _ = seq_logprobs(ids1, ad1, sl1, torch.tensor([len(pids)], device=dev),
                                      torch.tensor([len(c)], device=dev), keep_hooks=False)
            diffs.append((lp_u[0] - lp_p[k, :len(c)]).abs())
        d = torch.cat(diffs)
        print("finite: packed", bool(torch.isfinite(lp_p[m_p]).all()), " unpacked", bool(torch.isfinite(lp_u).all()),
              flush=True)
        parity = {"max_abs": round(float(d.max()), 4), "mean_abs": round(float(d.mean()), 5),
                  "tokens": int(d.numel())}
        print("packed vs unpacked log-probs:", parity, flush=True)
        if a.parity_only:
            return
        del lp_p, m_p, lp_u

    results = []
    for g in a.groups:
        for mb in a.micro:
            if mb > g:
                continue
            if mb == 0:
                pass
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t_ref = t_pol = t_opt = 0.0
            n_seq = n_tok = 0
            peak_ref = peak_pol = 0.0
            for cid in clips:
                inp = encode(cid)
                prompt_ids = inp["input_ids"][0]
                comps = [tok.encode(t, add_special_tokens=False) + [im_end] for t in rolls[cid][:g]]
                adv = torch.randn(g)                                   # stand-in advantages (shape is what matters)
                if mb == 0:
                    ad = inp["audio_data"].to(dev, torch.bfloat16)
                    sl = inp["audio_data_seqlens"].to(dev)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    with torch.no_grad(), model.disable_adapter():
                        ref_lp, _, _ = packed_logprobs(prompt_ids, comps, ad, sl, keep_hooks=False)
                    torch.cuda.synchronize(); t1 = time.perf_counter()
                    peak_ref = max(peak_ref, torch.cuda.max_memory_allocated() / 2**30)
                    lp, m, handles = packed_logprobs(prompt_ids, comps, ad, sl, keep_hooks=True)
                    ratio = torch.exp(lp - lp.detach())
                    kl = torch.exp(ref_lp - lp) - (ref_lp - lp) - 1
                    per_tok = -(ratio * adv.to(dev).unsqueeze(1)) + a.beta * kl
                    loss = ((per_tok * m).sum(1) / m.sum(1)).sum() / (g * len(clips))
                    loss.backward()
                    for x in handles:
                        x.remove()
                    torch.cuda.synchronize(); t2 = time.perf_counter()
                    peak_pol = max(peak_pol, torch.cuda.max_memory_allocated() / 2**30)
                    t_ref += t1 - t0
                    t_pol += t2 - t1
                    n_seq += g
                    n_tok += len(prompt_ids) + sum(len(c) for c in comps)
                    del lp, ref_lp, loss, per_tok, ratio, kl
                    continue
                for i in range(0, g, mb):
                    chunk = comps[i:i + mb]
                    L = len(prompt_ids) + max(len(c) for c in chunk)
                    ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
                    for j, c in enumerate(chunk):
                        ids[j, :len(prompt_ids)] = prompt_ids
                        ids[j, len(prompt_ids):len(prompt_ids) + len(c)] = torch.tensor(c)
                    ids = ids.to(dev)
                    ad = inp["audio_data"].to(dev, torch.bfloat16).repeat(len(chunk), 1, 1)
                    sl = inp["audio_data_seqlens"].to(dev).repeat(len(chunk))
                    cs = torch.full((len(chunk),), len(prompt_ids), device=dev)
                    cl = torch.tensor([len(c) for c in chunk], device=dev)
                    A = adv[i:i + mb].to(dev)

                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    with torch.no_grad(), model.disable_adapter():
                        ref_lp, _, _ = seq_logprobs(ids, ad, sl, cs, cl, keep_hooks=False)
                    torch.cuda.synchronize(); t1 = time.perf_counter()
                    peak_ref = max(peak_ref, torch.cuda.max_memory_allocated() / 2**30)

                    lp, m, handles = seq_logprobs(ids, ad, sl, cs, cl, keep_hooks=True)
                    ratio = torch.exp(lp - lp.detach())
                    kl = torch.exp(ref_lp - lp) - (ref_lp - lp) - 1                # k3 estimator, as in TRL
                    per_tok = -(ratio * A.unsqueeze(1)) + a.beta * kl
                    loss = (per_tok * m).sum() / m.sum() / (g * len(clips) / len(chunk))
                    loss.backward()
                    for x in handles:
                        x.remove()
                    torch.cuda.synchronize(); t2 = time.perf_counter()
                    peak_pol = max(peak_pol, torch.cuda.max_memory_allocated() / 2**30)
                    t_ref += t1 - t0
                    t_pol += t2 - t1
                    n_seq += len(chunk)
                    n_tok += int(ids.numel())
                    del lp, ref_lp, loss, per_tok, ratio, kl
            torch.cuda.synchronize(); t3 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(lora_params, 0.5)
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); t_opt = time.perf_counter() - t3
            scale = 16 / len(clips)
            row = {"G": g, "micro": "shared-prompt" if mb == 0 else mb, "clips_timed": len(clips), "sequences": n_seq,
                   "tokens_per_sequence_computed": round(n_tok / n_seq), "ref_s": round(t_ref, 2), "policy_fwd_bwd_s": round(t_pol, 2),
                   "optimizer_s": round(t_opt, 3), "s_per_sequence": round((t_ref + t_pol) / n_seq, 3),
                   "step_s_16_clips": round((t_ref + t_pol) * scale + t_opt, 1),
                   "peak_gib_ref": round(peak_ref, 1), "peak_gib_train": round(peak_pol, 1),
                   "peak_gib_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 1)}
            results.append(row)
            timer.add(f"train G={g} micro={mb} (16-clip step)", row["step_s_16_clips"])
            print(json.dumps(row), flush=True)

    timer.step_end(step=0)
    summary = {"model": a.model, "lora_rank": a.rank, "audio_lora": a.audio_lora, "lora_params_M": round(n_lora / 1e6, 1),
               "allocated_after_load_gib": round(mem_weights, 1), "packed_parity": parity, "torch": torch.__version__, "runs": results}
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(f"written: {out_dir.relative_to(ROOT)}/summary.json")


if __name__ == "__main__":
    main()
