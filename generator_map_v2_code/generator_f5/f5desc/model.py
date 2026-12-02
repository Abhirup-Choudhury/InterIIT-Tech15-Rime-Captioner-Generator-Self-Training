"""The description-conditioned F5 (F5 env): SPRING_F5's DiT, unchanged, plus one NEW cross-attention sub-layer after
each of its 22 blocks, reading Parler's Flan-T5 description states.

  x_frames -> [DiT block i (self-attention + FF, adaLN on the flow time)] -> + CrossAttn_i(frames, description) -> ...

- The cross-attention's output projection starts at ZERO, so at step 0 the model is exactly SPRING_F5 (check.py
  verifies this to float precision).
- No reference audio in training: the audio prompt is always zero (F5's "drop_audio_cond" state, which SPRING_F5 saw
  in 30% of its training steps), so the model speaks from text + description alone. The whole clip is the target.
  forward() still accepts F5's audio prompt (cond): generator_f5_ref tests whether the trained model can also take
  its voice from a reference clip (F5's normal cloning) while following the description.
- A learned NULL memory token is always present, so a dropped description (classifier-free guidance) attends to it
  alone instead of to nothing.
- Per-sample dropout for guidance: drop_text (F5's own text drop: the character tokens become filler, exactly as
  F5's TextEmbedding does it) and drop_desc (the description masked down to the null token).

Trainable: the cross-attention layers (+ the null token) always; the DiT itself only in stage 1b (config)."""
import torch
import torch.nn.functional as F
from torch import nn


class CrossAttn(nn.Module):
    def __init__(self, dim: int, mem_dim: int, heads: int = 8, dim_head: int = 64):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.dim_head = heads, dim_head
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, inner, bias=False)
        self.kv = nn.Linear(mem_dim, 2 * inner, bias=False)
        self.out = nn.Linear(inner, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mem, mem_mask):
        b, n, _ = x.shape
        q = self.q(self.norm(x)).view(b, n, self.heads, self.dim_head).transpose(1, 2)
        k, v = self.kv(mem).chunk(2, dim=-1)
        m = mem.shape[1]
        k = k.view(b, m, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, m, self.heads, self.dim_head).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mem_mask[:, None, None, :])
        return self.out(o.transpose(1, 2).reshape(b, n, -1))


class DescF5(nn.Module):
    def __init__(self, dit: nn.Module, mem_dim: int = 1024, heads: int = 8, dim_head: int = 64,
                 checkpointing: bool = False):
        super().__init__()
        self.dit = dit
        self.xattn = nn.ModuleList([CrossAttn(dit.dim, mem_dim, heads, dim_head) for _ in dit.transformer_blocks])
        self.null = nn.Parameter(torch.zeros(1, 1, mem_dim))
        self.checkpointing = checkpointing

    def memory(self, desc, desc_mask, drop_desc):
        """[null; description] with its mask; a dropped description keeps only the null token."""
        b = desc.shape[0]
        mem = torch.cat([self.null.to(desc.dtype).expand(b, 1, -1), desc], dim=1)
        keep = desc_mask & ~drop_desc[:, None]
        mask = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=desc.device), keep], dim=1)
        return mem, mask

    def forward(self, x, text, time, mask, desc, desc_mask, drop_text, drop_desc, cond=None, drop_cond=None,
                extra_in=None, film=None):
        """x (b, n, 100) noisy mel; text (b, nt) char ids (-1 = pad); time (b,); mask (b, n) valid frames or None;
        desc (b, m, 1024) / desc_mask (b, m); drop_text / drop_desc (b,) bool. -> predicted flow (b, n, 100).
        cond (b, n, 100) = F5's audio prompt (a reference clip's mel in its first frames, zeros after), drop_cond (b,)
        bool = F5's drop_audio_cond per sample. cond None = no reference (the state training used): exactly the
        computation this model was trained and probed with.
        extra_in (b, n, dim) is added to the input embedding; film(i, h) -> (scale, shift) of shape (b, n, dim) modulates
        the hidden states before block i as h * (1 + scale) + shift (generator_f5_ctrl's control map). Both None = the
        computation above, unchanged."""
        dit = self.dit
        b, n = x.shape[:2]
        if time.ndim == 0:
            time = time.repeat(b)
        t = dit.time_embed(time)
        seq_len = n if mask is None else mask.sum(dim=1)
        te = dit.text_embed(text, seq_len=seq_len, drop_text=False)
        if bool(drop_text.any()):
            tu = dit.text_embed(text, seq_len=seq_len, drop_text=True)
            te = torch.where(drop_text[:, None, None], tu, te)
        if cond is None:
            h = dit.input_embed(x, torch.zeros_like(x), te, drop_audio_cond=True, audio_mask=mask)
        else:
            c = cond.to(x.dtype)
            if drop_cond is not None:
                c = torch.where(drop_cond[:, None, None], torch.zeros_like(c), c)
            h = dit.input_embed(x, c, te, drop_audio_cond=False, audio_mask=mask)
        if extra_in is not None:
            h = h + extra_in.to(h.dtype)
        rope = dit.rotary_embed.forward_from_seq_len(n)
        mem, mmask = self.memory(desc, desc_mask, drop_desc)
        mem = mem.to(h.dtype)
        for bi, (blk, xa) in enumerate(zip(dit.transformer_blocks, self.xattn)):
            if film is not None:
                sc, sh = film(bi, h)
                h = h * (1 + sc.to(h.dtype)) + sh.to(h.dtype)
            if self.checkpointing and self.training:
                h = torch.utils.checkpoint.checkpoint(lambda hh, tt, _b=blk: _b(hh, tt, mask=mask, rope=rope), h, t,
                                                      use_reentrant=False)       # _b: bound now, not at backward time
                h = h + torch.utils.checkpoint.checkpoint(xa, h, mem, mmask, use_reentrant=False)
            else:
                h = blk(h, t, mask=mask, rope=rope)
                h = h + xa(h, mem, mmask)
        h = dit.norm_out(h, t)
        return dit.proj_out(h)

    # ---- what a checkpoint stores: the new layers always, the DiT only when it was trained
    def new_state(self) -> dict:
        return {"xattn": self.xattn.state_dict(), "null": self.null.detach().cpu()}

    def load_new_state(self, st: dict):
        self.xattn.load_state_dict(st["xattn"])
        with torch.no_grad():
            self.null.copy_(st["null"])


def build(cfm, cfg_model: dict, device) -> DescF5:
    m = DescF5(cfm.transformer, mem_dim=int(cfg_model.get("mem_dim", 1024)), heads=int(cfg_model.get("heads", 8)),
               dim_head=int(cfg_model.get("dim_head", 64)), checkpointing=bool(cfg_model.get("checkpointing", True)))
    return m.to(device)


def load_trained(ckpt_dir, device, weights: str = "ema", load_weights: bool = True):
    """A trained checkpoint dir (train.py) -> (DescF5 in eval mode, its saved config). The base is SPRING_F5; the
    DiT's own weights are overlaid when the checkpoint trained them.
    load_weights=False: only the architecture from meta.json (SPRING_F5 + zero-initialised cross-attention); the
    caller MUST then load a full state (a map-model checkpoint's "desc_model"), as f5ctrl.model does. Lets a map-model
    checkpoint load without this description checkpoint's weight file (only its meta.json is needed)."""
    import json
    from pathlib import Path
    from . import f5base
    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    cfm = f5base.load_cfm(device, meta["base_weights"])
    m = build(cfm, meta["model"], device)
    if meta.get("grow_ffn"):                           # generator_ablations test C: grown FFN halves (growffn.py)
        from .growffn import apply
        apply(m.dit, meta["grow_ffn"])
        m.to(device)
    if load_weights:
        st = torch.load(ckpt_dir / f"{weights}.pt", map_location="cpu", weights_only=True)
        m.load_new_state(st)
        if "dit" in st:
            m.dit.load_state_dict(st["dit"])
    m.eval()
    return m, cfm, meta
