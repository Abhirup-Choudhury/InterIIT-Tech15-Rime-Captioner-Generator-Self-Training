"""EXPERIMENTAL: the MOSS policy with the Qwen decoder layers in LLM.int8 (bitsandbytes), for benchmarking only.

Not used by the pipeline. `rime_grpo/train/loop_int8.py` swaps these functions in for the ones in moss_policy.py.

What is quantized: the 252 linear projections of `language_model.layers.*` (q, k, v, o, gate, up, down x 36), i.e.
~6.95 B parameters, 13.9 GB in bf16 -> ~7 GB in int8. Everything else stays bf16: embeddings, final norm, `lm_head`,
the audio encoder, `audio_adapter` and the DeepStack mergers ("Qwen backbone only").

This follows the TRL / PEFT QLoRA recipe (`BitsAndBytesConfig` -> `from_pretrained`, PEFT LoRA on
`bnb.nn.Linear8bitLt`), with two deliberate differences:
- no `peft.prepare_model_for_kbit_training`: it casts every non-int8 parameter to fp32 (several GB more), which this
  loop does not need (the frozen base is never updated, LoRA params are made fp32 below as in moss_policy.py);
- vLLM sync: TRL's colocate sync (trl/generation/vllm_generation.py) only dequantizes 4-bit `Params4bit`; an 8-bit
  base weight would reach vLLM as raw int8. Here int8 base weights are dequantized (or taken from a bf16 copy in CPU
  RAM) before the LoRA delta is added.

Push sources (`RIME_INT8_PUSH`):
  dequant   vLLM gets dequant(int8) + LoRA: the weights the trainer uses (only the activation quantization of the
            LLM.int8 matmul differs). Default.
  cpu_bf16  vLLM gets the original bf16 weights (pinned CPU copy, ~14 GB RAM per process) + LoRA: vLLM samples from
            exactly the round-1 model + LoRA, the trainer scores with the int8 approximation of it.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from . import moss_compat
from .moss_policy import set_grad_ckpt

LLM_LAYER_PREFIX = "language_model.layers."
SKIP_MODULES = ["audio_encoder", "audio_adapter", "deepstack_audio_merger_list", "lm_head"]
EXPECTED_INT8 = 252
_CPU_BF16: dict[str, torch.Tensor] = {}      # checkpoint name -> pinned bf16 weight (push source cpu_bf16)


def _patch_bnb_saved_input() -> bool:
    """bitsandbytes' MatMul8bitLt keeps its input as a ctx attribute (`ctx.tensors = (CAt, subA, A)`), not through
    `save_for_backward`, so gradient checkpointing cannot drop it: every int8 linear of every layer holds its input
    until backward (+14 GiB at 8 completions of a 3.7k-token prompt, measured). With a frozen weight
    (needs_input_grad[1] False) backward only uses state.CB / state.SCB, so the saved tensors are released here.
    Gradients are unchanged (bench/int8_backbone_check.py compares them). Applied once, process-wide."""
    from bitsandbytes.autograd._functions import MatMul8bitLt
    if getattr(MatMul8bitLt, "_rime_patched", False):
        return True
    orig = MatMul8bitLt.forward

    def forward(ctx, A, B, out=None, bias=None, state=None):
        y = orig(ctx, A, B, out, bias, state)
        if not ctx.is_empty and not ctx.needs_input_grad[1]:
            ctx.tensors = (None, None, None)
        return y

    MatMul8bitLt.forward = staticmethod(forward)
    MatMul8bitLt._rime_patched = True
    return True


def settings() -> dict:
    return {"threshold": float(os.environ.get("RIME_INT8_THRESHOLD", "6.0")),
            "push": os.environ.get("RIME_INT8_PUSH", "dequant"),
            "free_saved_input": os.environ.get("RIME_INT8_FREE_INPUT", "1") == "1"}


def _is_int8(mod) -> bool:
    import bitsandbytes as bnb
    return isinstance(mod, bnb.nn.Linear8bitLt)


def int8_module_names(core) -> list[str]:
    return [n for n, m in core.named_modules() if _is_int8(m) and not n.endswith(".base_layer")] + \
           [n[: -len(".base_layer")] for n, m in core.named_modules() if _is_int8(m) and n.endswith(".base_layer")]


def _load_cpu_bf16(model_dir: str, names: list[str]) -> int:
    """Original bf16 weights of the quantized modules, pinned in CPU RAM, under the checkpoint names."""
    from safetensors import safe_open
    want = {f"{n}.weight" for n in names}
    idx = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k in want:
        by_file.setdefault(idx[k], []).append(k)
    n = 0
    for fn, keys in by_file.items():
        with safe_open(str(Path(model_dir) / fn), framework="pt") as f:
            for k in keys:
                _CPU_BF16[k] = f.get_tensor(k).to(torch.bfloat16).pin_memory()
                n += _CPU_BF16[k].numel() * 2
    return n


def load_policy_int8(model_dir: str, device: torch.device, rank: int = 32, alpha: int = 64, dropout: float = 0.0,
                     targets: str = "", grad_ckpt: str = "all"):
    """Same signature and return value as moss_policy.load_policy, with the Qwen decoder linears in LLM.int8."""
    from peft import LoraConfig, get_peft_model
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor
    from transformers import BitsAndBytesConfig

    s = settings()
    if s["free_saved_input"]:
        _patch_bnb_saved_input()
    qc = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=s["threshold"],
                            llm_int8_skip_modules=SKIP_MODULES)
    dev = torch.device(device)
    model = MossAudioModel.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
                                           quantization_config=qc,
                                           device_map={"": dev.index if dev.index is not None else 0})
    names = int8_module_names(model)
    wrong = [n for n in names if not n.startswith(LLM_LAYER_PREFIX)]
    if len(names) != EXPECTED_INT8 or wrong:
        raise RuntimeError(f"expected exactly {EXPECTED_INT8} int8 linears under {LLM_LAYER_PREFIX}*, got "
                           f"{len(names)} (outside: {wrong[:5]})")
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
    for p in params:                 # LoRA weights (and so AdamW state) in fp32, as in moss_policy.load_policy
        p.data = p.data.float()
    if s["push"] == "cpu_bf16" and not _CPU_BF16:
        _load_cpu_bf16(model_dir, names)
    elif s["push"] not in ("dequant", "cpu_bf16"):
        raise ValueError(f"RIME_INT8_PUSH must be dequant or cpu_bf16, not {s['push']!r}")
    return model, core, proc, params


def _base_weight(mod_name: str, base_layer, p: torch.Tensor, source: str) -> torch.Tensor:
    if not _is_int8(base_layer):
        return p
    if source == "cpu_bf16":
        return _CPU_BF16[f"{mod_name}.weight"].to(p.device, non_blocking=True)
    from peft.utils.integrations import dequantize_bnb_weight
    return dequantize_bnb_weight(p, state=base_layer.state)


@torch.no_grad()
def iter_merged_weights_int8(core, source: str | None = None):
    """As moss_policy.iter_merged_weights (same names, same order), int8 base weights restored to bf16 first."""
    source = source or settings()["push"]
    mods = dict(core.named_modules())
    lora = {n: m for n, m in mods.items() if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})}
    for name, p in core.named_parameters():
        if "lora_" in name:
            continue
        if ".base_layer." in name:
            mod, leaf = name.split(".base_layer.")
            if leaf == "weight":
                m = lora[mod]
                w = _base_weight(mod, m.base_layer, p, source)
                delta = (m.lora_B["default"].weight @ m.lora_A["default"].weight) * m.scaling["default"]
                yield f"{mod}.weight", (w.float() + delta.float()).to(torch.bfloat16)
            else:
                yield f"{mod}.{leaf}", p
        elif _is_int8(mods.get(name.rsplit(".", 1)[0])) and name.endswith(".weight"):
            mod = name.rsplit(".", 1)[0]          # int8 linear without LoRA (not the case with the llm targets)
            yield name, _base_weight(mod, mods[mod], p, source).to(torch.bfloat16)
        else:
            yield name, p


def sync_vllm_weights_int8(llm, vmodel, core, check_coverage: bool = False) -> dict:
    """moss_policy.sync_vllm_weights with iter_merged_weights_int8 (vLLM was put to sleep with level 2)."""
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    llm.wake_up(tags=["weights"])
    loaded, n = set(), 0
    for name, tensor in iter_merged_weights_int8(core):
        got = vmodel.load_weights([(name, tensor)])
        if check_coverage and got:
            loaded |= set(got)
        n += 1
    llm.wake_up(tags=["kv_cache"])
    llm.reset_prefix_cache()
    out = {"tensors_pushed": n, "seconds": round(time.perf_counter() - t0, 2), "int8_push": settings()["push"]}
    if check_coverage:
        params = {k for k, _ in vmodel.named_parameters()}
        out.update({"vllm_params": len(params), "vllm_params_loaded": len(params & loaded),
                    "vllm_params_missing": sorted(params - loaded)[:20]})
    return out
