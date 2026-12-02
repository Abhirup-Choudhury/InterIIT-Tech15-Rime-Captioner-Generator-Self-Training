"""Grow-FFN (Adila et al., arXiv 2603.08647, "Grow, Don't Overwrite"): function-preserving widening of the feed-forward
layer of chosen DiT blocks (generator_ablations test C).

    FF(x) -> 0.5 * FF_orig(x) + 0.5 * FF_grown(x),   FF_grown = an exact copy of FF_orig at growth time
This equals widening W1 to [W1, W1] and W2 to [0.5 W2; 0.5 W2], so at step 0 the block computes exactly what it did
(0.5 y + 0.5 y = y in floating point; check: max |difference| = 0). In "G-Freeze" training the original half stays
frozen (SPRING_F5's knowledge of Indian speech cannot be overwritten) and only the grown half, the cross-attention and
the map layers train.

spec = {"blocks": [i, ...], "mode": "freeze"}: stored in a checkpoint's meta.json under "grow_ffn"; load_trained()
applies it before loading the weights, so every loader (adapters, probes, f5ctrl) gets the grown model."""
import copy

import torch
from torch import nn


class GrownFF(nn.Module):
    def __init__(self, orig: nn.Module):
        super().__init__()
        self.orig = orig
        self.grown = copy.deepcopy(orig)

    def forward(self, x):
        return 0.5 * self.orig(x) + 0.5 * self.grown(x)


def apply(dit: nn.Module, spec: dict | None) -> list[int]:
    """Grow the FFN of spec['blocks'] in place (idempotent). -> the grown block indices."""
    if not spec:
        return []
    done = []
    for i in spec["blocks"]:
        blk = dit.transformer_blocks[int(i)]
        if not isinstance(blk.ff, GrownFF):
            blk.ff = GrownFF(blk.ff)
        done.append(int(i))
    return done


def grown_params(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if ".ff.grown." in n]


def freeze_for(model: nn.Module, extra: list[nn.Parameter]) -> list[nn.Parameter]:
    """G-Freeze: every parameter frozen except the grown halves and `extra` (cross-attention, null, map layers).
    -> the trainable list."""
    keep = {id(p) for p in grown_params(model)} | {id(p) for p in extra}
    out = []
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
        if id(p) in keep:
            out.append(p)
    return out


def block_shift(dit_a: dict, dit_b: dict, n_blocks: int) -> list[float]:
    """Per-block Frobenius norm of the FFN weight change between two DiT state dicts (block selection)."""
    out = []
    for i in range(n_blocks):
        s = 0.0
        for k in (f"transformer_blocks.{i}.ff.ff.0.0.weight", f"transformer_blocks.{i}.ff.ff.2.weight"):
            s += float((dit_a[k].float() - dit_b[k].float()).pow(2).sum())
        out.append(s ** 0.5)
    return out


@torch.no_grad()
def identity_check(dit: nn.Module, spec: dict, dim: int) -> float:
    """max |output difference| of one grown block's FFN before vs after growth (0.0 expected)."""
    i = int(spec["blocks"][0])
    blk = dit.transformer_blocks[i]
    x = torch.randn(2, 7, dim, device=next(dit.parameters()).device)
    ff = blk.ff.orig if isinstance(blk.ff, GrownFF) else blk.ff
    y0 = ff(x)
    y1 = GrownFF(ff)(x)
    return float((y0 - y1).abs().max())
