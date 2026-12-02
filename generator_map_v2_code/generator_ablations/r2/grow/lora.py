"""LoRA on the DiT's linear layers (F5 env). B starts at zero, so at step 0 the model is exactly what it wraps.
merged_state() folds every adapter into its base weight and returns a state dict with the ORIGINAL key names, so a
GROW-RL checkpoint loads with f5ctrl.model.load_trained like any map-model checkpoint (no LoRA code at inference)."""
import math

import torch
from torch import nn

TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.ff.0.0", "ff.ff.2")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + ((x.to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()) * self.scale).to(y.dtype)


def apply(dit: nn.Module, r: int, alpha: float) -> list[nn.Parameter]:
    """Wrap TARGETS in every transformer block; freeze the base weights. -> the LoRA parameters."""
    params = []
    for blk in dit.transformer_blocks:
        for path in TARGETS:
            parent, name = blk, path.split(".")
            for p in name[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            leaf = name[-1]
            base = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
            if isinstance(base, LoRALinear):
                continue
            w = LoRALinear(base, r, alpha)
            for p in base.parameters():
                p.requires_grad_(False)
            if leaf.isdigit():
                parent[int(leaf)] = w
            else:
                setattr(parent, leaf, w)
            params += [w.lora_A, w.lora_B]
    return params


@torch.no_grad()
def merged_state(module: nn.Module) -> dict:
    """module.state_dict() with every LoRALinear folded: '<x>.base.weight' + scale * B @ A -> '<x>.weight'."""
    wraps = {n: m for n, m in module.named_modules() if isinstance(m, LoRALinear)}
    out = {}
    for k, v in module.state_dict().items():
        if ".lora_" in k:
            continue
        pre = next((n for n in wraps if k.startswith(n + ".base.")), None)
        if pre is None:
            out[k] = v.detach().cpu()
            continue
        nk = pre + "." + k[len(pre) + len(".base."):]
        if nk.endswith(".weight"):
            m = wraps[pre]
            v = v + (m.lora_B @ m.lora_A).to(v.dtype) * m.scale
        out[nk] = v.detach().cpu()
    return out
