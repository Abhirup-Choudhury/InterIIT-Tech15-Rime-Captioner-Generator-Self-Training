"""The map-conditioned F5 (F5 env): generator_f5's trained description model (DescF5) + the control map (maps.py).

  map (b, n, C) -> Linear -> added to the input embedding                     (zero-initialised)
              -> per block i: Linear -> (scale_i, shift_i), h <- h * (1 + scale_i) + shift_i before block i
                                                                              (zero-initialised: FiLM per frame)
At step 0 the model is exactly the description model it starts from (check.py). The map reaches every layer (not
only the input), which is what makes a condition hard to ignore. A dropped map is the all-zero map = "nothing known"
(every value channel has a known flag), so dropout needs no extra token."""
import json
from pathlib import Path

import torch
from torch import nn

from . import maps


class CtrlF5(nn.Module):
    def __init__(self, desc_model, n_ch: int = maps.C):
        super().__init__()
        self.m = desc_model
        dim = desc_model.dit.dim
        self.inp = nn.Linear(n_ch, dim)
        self.film = nn.ModuleList([nn.Linear(n_ch, 2 * dim) for _ in desc_model.dit.transformer_blocks])
        for lin in [self.inp, *self.film]:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    @property
    def dit(self):
        return self.m.dit

    def forward(self, x, text, time, mask, desc, desc_mask, drop_text, drop_desc, ctrl=None, drop_ctrl=None, **kw):
        """ctrl (b, n, C) map or None (= zeros); drop_ctrl (b,) bool zeroes a sample's map."""
        if ctrl is None:
            return self.m(x, text, time, mask, desc, desc_mask, drop_text, drop_desc, **kw)
        c = ctrl.to(x.dtype)
        if drop_ctrl is not None:
            c = c * (~drop_ctrl).to(c.dtype)[:, None, None]
        extra = self.inp(c)

        def film(i, h):
            return self.film[i](c).chunk(2, dim=-1)
        return self.m(x, text, time, mask, desc, desc_mask, drop_text, drop_desc, extra_in=extra, film=film, **kw)

    def ctrl_state(self) -> dict:
        return {"inp": self.inp.state_dict(), "film": self.film.state_dict()}

    def load_ctrl_state(self, st: dict):
        self.inp.load_state_dict(st["inp"])
        self.film.load_state_dict(st["film"])


def build(f5_ckpt, device, weights: str = "ema", n_ch: int = maps.C, load_weights: bool = True) -> CtrlF5:
    """generator_f5's trained checkpoint (DescF5 + its DiT) wrapped with zero-initialised map layers for n_ch channels.
    load_weights=False: the description model's architecture only (its weights must come from a map checkpoint's
    "desc_model" right after: load_trained / warm_start do that)."""
    from f5desc.model import load_trained
    dm, cfm, meta = load_trained(f5_ckpt, device, weights, load_weights=load_weights)
    m = CtrlF5(dm, n_ch).to(device)
    m.f5_meta, m.cfm = meta, cfm
    return m


def save(model: CtrlF5, d: Path, ema: dict | None, full: bool, meta: dict):
    """ema.pt / raw.pt: the map layers always; the description model's whole state (DiT, cross-attention, null) when
    it trained (stage b)."""
    d.mkdir(parents=True, exist_ok=True)
    for kind in ("ema", "raw"):
        src = {n: (ema[n] if kind == "ema" and ema and n in ema else p.detach()) for n, p in model.named_parameters()}
        st = {"ctrl": {"inp": {k[4:]: v.cpu() for k, v in src.items() if k.startswith("inp.")},
                       "film": {k[5:]: v.cpu() for k, v in src.items() if k.startswith("film.")}}}
        if full:
            sd = model.m.state_dict()
            st["desc_model"] = {k: (src["m." + k] if ("m." + k) in src else v).detach().cpu() for k, v in sd.items()}
        torch.save(st, d / f"{kind}.pt")
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def warm_start(model: CtrlF5, ckpt_dir, weights: str = "ema") -> dict:
    """Load an earlier map model (e.g. version 1, 18 channels) into a model with MORE channels (version 2): its map
    layers' weights fill the first columns, the new channels' columns stay zero (so at step 0 the new model is exactly
    the old one), and its description-model state (DiT, cross-attention) is loaded when the checkpoint has it."""
    st = torch.load(Path(ckpt_dir) / f"{weights}.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for lin, old in [(model.inp, st["ctrl"]["inp"])] + [(model.film[i], {k.split(".", 1)[1]: v for k, v in st["ctrl"]["film"].items()
                                                                          if k.split(".", 1)[0] == str(i)}) for i in range(len(model.film))]:
            w = old["weight"]
            assert w.shape[0] == lin.weight.shape[0] and w.shape[1] <= lin.weight.shape[1], (w.shape, lin.weight.shape)
            lin.weight.zero_()
            lin.weight[:, :w.shape[1]] = w.to(lin.weight.dtype)
            lin.bias.copy_(old["bias"])
    if "desc_model" in st:
        model.m.load_state_dict(st["desc_model"])
    return {"from": str(ckpt_dir), "old_channels": int(st["ctrl"]["inp"]["weight"].shape[1]), "new_channels": model.inp.in_features,
            "desc_model_loaded": "desc_model" in st}


def load_trained(ckpt_dir, device, weights: str = "ema") -> tuple[CtrlF5, dict]:
    ckpt_dir = Path(ckpt_dir)
    from f5desc.paths import relocate
    meta = relocate(json.loads((ckpt_dir / "meta.json").read_text()))          # the project may have moved
    st = torch.load(ckpt_dir / f"{weights}.pt", map_location="cpu", weights_only=True)
    m = build(meta["f5_ckpt"], device, "ema", len(meta.get("channels", maps.CHANNELS)),
              load_weights="desc_model" not in st)   # a full checkpoint overwrites every description-model weight
    m.load_ctrl_state(st["ctrl"])
    if "desc_model" in st:
        m.m.load_state_dict(st["desc_model"])
    elif meta.get("init_from"):                     # stage a after another checkpoint: not used by this pipeline
        raise ValueError("stage-a checkpoints carry only the map layers and load on top of meta['f5_ckpt']")
    m.eval()
    return m, meta
