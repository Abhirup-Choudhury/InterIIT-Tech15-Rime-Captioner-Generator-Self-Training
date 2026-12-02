"""Make the MOSS-Audio reference code (written for transformers 4.57) run under transformers 5.

Two incompatibilities, both fixed here without touching the third_party code:

1. In transformers 5 `WhisperEncoderLayer.forward` returns a tensor instead of a tuple.
MOSS's audio encoder does `x = layer(...)[0]`, which under 5.x silently takes the first *batch element* instead of
the first tuple item; it then crashes in the next layer's attention ("size of tensor a (50) must match the size of
tensor b (20)"). We wrap each encoder layer so it returns a 1-tuple again.

2. transformers 5 `generate` no longer passes `cache_position`, which MOSS's `prepare_inputs_for_generation` uses
   to tell the prefill from the decode steps. Without it every decode step re-feeds the whole sequence with the audio
   ("expanded size 340 must match 339"). The replacement decides from the KV-cache length instead.

3. The audio encoder's sinusoidal position table (`inv_timescales`) is a non-persistent buffer, so it is not in the
   checkpoint. transformers 5 builds the model on the meta device; loaded with `dtype=torch.bfloat16` and moved with
   `.to("cuda")` the buffer stays uninitialised memory and the audio features come out NaN (seen in
   bench/train_step_bench.py; the `dtype="auto", device_map=...` path happened to be fine). We recompute it.
"""
from __future__ import annotations

import math
import types

import torch


def _tuple_forward(orig):
    def forward(*args, **kwargs):
        kwargs.pop("layer_head_mask", None)      # removed in transformers 5
        out = orig(*args, **kwargs)
        return (out,) if isinstance(out, torch.Tensor) else out
    return forward


def _prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None,
                                   **kwargs):
    past = past_key_values.get_seq_length() if past_key_values is not None else 0
    position_ids = kwargs.get("position_ids")
    audio = {k: kwargs.get(k) for k in ("audio_data", "audio_input_mask", "audio_data_seqlens")}
    if past > 0:                                   # decode step: only the new token(s), no audio
        input_ids = input_ids[:, past:]
        if position_ids is not None:
            position_ids = position_ids[:, past:]
        audio = dict.fromkeys(audio)
    if inputs_embeds is not None and past == 0:
        model_inputs = {"inputs_embeds": inputs_embeds}
    else:
        model_inputs = {"input_ids": input_ids}
    model_inputs.update({"past_key_values": past_key_values, "use_cache": kwargs.get("use_cache"),
                         "attention_mask": attention_mask, "position_ids": position_ids, **audio})
    return model_inputs


def _fix_position_buffers(model) -> int:
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "SinusoidsPositionEmbedding":
            dim = mod.inv_timescales.numel() * 2
            inc = math.log(10000.0) / (dim // 2 - 1)
            mod.inv_timescales = torch.exp(-inc * torch.arange(dim // 2, device=mod.inv_timescales.device).float())
            n += 1
    return n


def apply(model) -> int:
    """Patch a MossAudioModel in place (call after it is on its device). Returns the number of encoder layers patched."""
    enc = model.audio_encoder
    if _fix_position_buffers(model) == 0:
        raise RuntimeError("no SinusoidsPositionEmbedding found: MOSS code changed, re-check moss_compat")
    n = 0
    for layer in enc.layers:
        if not getattr(layer, "_moss_compat", False):
            layer.forward = _tuple_forward(layer.forward)
            layer._moss_compat = True
            n += 1
    model.prepare_inputs_for_generation = types.MethodType(_prepare_inputs_for_generation, model)
    return n
