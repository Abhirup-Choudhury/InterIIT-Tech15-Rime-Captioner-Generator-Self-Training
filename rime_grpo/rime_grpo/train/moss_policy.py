"""The trainable MOSS policy in plain PyTorch: loading, LoRA, packed log-probs, and weight export for vLLM.

- `load_policy`      MossAudioModel (third_party/MOSS-Audio/src) in bf16 + transformers-5 fixes (moss_compat) +
                     a fresh PEFT LoRA; gradient checkpointing on, audio encoder kept in eval mode (dropout 0.1).
- `packed_logprobs`  one row per clip: the prompt once, then all G completions. Each completion attends to the
                     prompt and to itself, with the position ids it would have alone, so the log-probs equal the
                     one-sequence-per-completion ones (bench/train_step_bench.py: 0.005 nats mean difference) at
                     ~2.5x less compute for G = 8. DeepStack hooks can be kept registered until backward is done
                     (needed with gradient checkpointing, see moss_compat).
- `iter_merged_weights`  (name, tensor) for every parameter, LoRA deltas merged in, under the checkpoint's names,
                     ready for vLLM's `model.load_weights`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.utils.checkpoint

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "third_party" / "MOSS-Audio") not in sys.path:
    sys.path.insert(0, str(ROOT / "third_party" / "MOSS-Audio"))

from . import moss_compat  # noqa: E402

LLM_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
AUDIO_TARGETS = r"|.*(audio_adapter|deepstack_audio_merger_list\.\d+)\.(gate_proj|up_proj|down_proj)"   # as round 1
TARGETS = {"llm": LLM_TARGETS, "llm+audio": LLM_TARGETS + AUDIO_TARGETS}


def set_grad_ckpt(core, mode: str = "all") -> int:
    """Gradient checkpointing per LLM layer: "all", "every_2" (odd layers keep their activations) or "none".
    Checkpointed layers are re-run during backward (less memory, more time). Returns the number checkpointed."""
    layers = core.language_model.layers
    n = 0
    for i, layer in enumerate(layers):
        on = mode == "all" or (mode == "every_2" and i % 2 == 0)
        if hasattr(layer, "gradient_checkpointing"):
            layer.gradient_checkpointing = on
            n += on
    return n


def load_policy(model_dir: str, device: torch.device, rank: int = 32, alpha: int = 64, dropout: float = 0.0,
                targets: str = LLM_TARGETS, grad_ckpt: str = "all"):
    from peft import LoraConfig, get_peft_model
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor

    model = MossAudioModel.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    moss_compat.apply(model)
    proc = MossAudioProcessor.from_pretrained(model_dir, enable_time_marker=True)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=targets, bias="none"))
    core = model.base_model.model
    model.train()
    core.audio_encoder.eval()
    set_grad_ckpt(core, grad_ckpt)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:                 # LoRA weights (and so AdamW state) in fp32
        p.data = p.data.float()
    return model, core, proc, params


def _head_logp(core, hs: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Log-prob of `tgt` under the output layer, for hidden states `hs` [n, D]."""
    return -torch.nn.functional.cross_entropy(core.lm_head(hs).float(), tgt, reduction="none")


def packed_logprobs(core, proc, prompt_ids: torch.Tensor, comps: list[list[int]], audio_data: torch.Tensor,
                    seqlens: torch.Tensor, device, keep_hooks: bool = False, head_chunk: int = 1024,
                    head_ckpt: bool = True):
    """Returns (logp [G, Lmax] fp32, mask [G, Lmax] bool, hook handles to remove after backward).

    The output layer runs only on completion positions, in chunks of `head_chunk` tokens. With `head_ckpt` (and
    gradients on) each chunk is checkpointed: its 152k-wide logits are not kept for backward but recomputed, which
    saves ~3 GB per clip at G = 8 for one extra pass of the output layer."""
    P = len(prompt_ids)
    ids = torch.cat([prompt_ids] + [torch.tensor(c) for c in comps]).unsqueeze(0).to(device)
    seg = torch.cat([torch.full((P,), -1)] + [torch.full((len(c),), k) for k, c in enumerate(comps)]).to(device)
    pos = torch.cat([torch.arange(P)] + [torch.arange(P, P + len(c)) for c in comps]).unsqueeze(0).to(device)
    ar = torch.arange(ids.shape[1], device=device)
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
        pred[k, 1:L] = torch.arange(o, o + L - 1)          # the first token is predicted by the last prompt token
        tgt[k, :L] = torch.tensor(c)
        mask[k, :L] = True
        o += L
    pred, tgt, mask = pred.to(device), tgt.to(device), mask.to(device)
    hs, tg = h[pred[mask]], tgt[mask]                       # valid completion positions only, [n, D] / [n]
    use_ckpt = head_ckpt and torch.is_grad_enabled() and hs.requires_grad
    parts = []
    for i in range(0, hs.shape[0], head_chunk):
        a, b = hs[i:i + head_chunk], tg[i:i + head_chunk]
        if use_ckpt:
            parts.append(torch.utils.checkpoint.checkpoint(_head_logp, core, a, b, use_reentrant=False))
        else:
            parts.append(_head_logp(core, a, b))
    logp = torch.zeros(mask.shape, dtype=torch.float32, device=device)
    logp = logp.masked_scatter(mask, torch.cat(parts))
    return logp, mask, handles


@torch.no_grad()
def iter_merged_weights(core):
    """Every parameter of the MOSS model under its checkpoint name, LoRA merged (W + B A * scaling)."""
    lora = {n: m for n, m in core.named_modules() if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})}
    for name, p in core.named_parameters():
        if "lora_" in name:
            continue
        if ".base_layer." in name:
            mod, leaf = name.split(".base_layer.")
            if leaf == "weight":
                m = lora[mod]
                delta = (m.lora_B["default"].weight @ m.lora_A["default"].weight) * m.scaling["default"]
                yield f"{mod}.weight", (p.float() + delta.float()).to(p.dtype)
            else:
                yield f"{mod}.{leaf}", p
        else:
            yield name, p


def sync_vllm_weights(llm, vmodel, core, check_coverage: bool = False) -> dict:
    """Push the current policy (LoRA merged) into a colocated vLLM engine that was put to sleep with level 2.

    Level 2 discards vLLM's weights, so every parameter must be pushed, not only the LoRA-targeted ones: anything
    left out would be uninitialised memory. With `check_coverage` the names vLLM reports as loaded are compared with
    all of its parameters and the missing ones are returned (expected: none).
    """
    import time
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    llm.wake_up(tags=["weights"])
    loaded, n = set(), 0
    for name, tensor in iter_merged_weights(core):
        got = vmodel.load_weights([(name, tensor)])
        if check_coverage and got:
            loaded |= set(got)
        n += 1
    llm.wake_up(tags=["kv_cache"])
    llm.reset_prefix_cache()
    out = {"tensors_pushed": n, "seconds": round(time.perf_counter() - t0, 2)}
    if check_coverage:
        params = {k for k, _ in vmodel.named_parameters()}
        out.update({"vllm_params": len(params), "vllm_params_loaded": len(params & loaded),
                    "vllm_params_missing": sorted(params - loaded)[:20]})
    return out


def lora_state(params_named) -> dict:
    return {n: p.detach().cpu() for n, p in params_named}


def named_trainable(model) -> list:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def flat_grad(params) -> torch.Tensor:
    """All gradients as one fp32 vector (zeros where a parameter got no gradient)."""
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float() for p in params])


def set_flat_grad(params, flat: torch.Tensor) -> None:
    o = 0
    for p in params:
        n = p.numel()
        p.grad = flat[o:o + n].view_as(p).to(p.dtype).clone()
        o += n


def checksum(params) -> float:
    """Order-sensitive fingerprint of the trainable weights (compared across GPUs after every update)."""
    tot = 0.0
    for i, p in enumerate(params):
        tot += float(p.detach().double().sum()) * (1.0 + (i % 7) * 0.125) + float(p.detach().double().abs().sum())
    return tot
