"""Sampling the map model (F5 env): generator_f5's Euler loop on F5's time grid, with the map as a third condition.

    v = v(text, desc, map) + w * (v(text, desc, map) - v(none)) + w_map * (v(text, desc, map) - v(text, desc, no map))
v(none) drops text, description AND map (the unconditional branch the training dropout taught); w_map > 0 adds the
third pass (guidance on the map: more of it = the map followed more strictly).
Options against guidance over-shoot (dead-silent pauses, razor-sharp onsets: generator_f5_ctrl measured -81 dB pauses
vs -37..-51 dB in real speech):
  uncond_map  the unconditional branch keeps the map (drops only text + description), so the text guidance w no
              longer amplifies the map's "pause = silence" direction
  rescale     guidance rescale (Lin et al. 2024): the guided velocity's per-sample std is pulled back toward the
              conditional velocity's, mixed with weight rescale (0 = off, 0.7 = the paper's default)
generator_ablations options (all off by default = exactly the computation above; check: identical output):
  gi          guidance interval (Kynkaenniemi et al., NeurIPS 2024): (t_lo, w_lo). Steps with flow time t < t_lo use
              guidance w_lo instead of w (the early steps decide the voice; strong guidance there pulls every seed to
              one "mean voice")
  apg         adaptive projected guidance (Sadat et al., ICLR 2025): eta. The part of (v_c - v_u) parallel to v_c is
              scaled by eta (0 = removed, 1 = plain CFG): it over-saturates; the orthogonal part is kept
  cfg_zero    CFG-Zero* (Fan et al., 2025): v_u is scaled by s* = <v_c, v_u> / |v_u|^2 per sample (the optimal
              projection) and the first cfg_zero steps output zero velocity
  refs        F5's audio prompt: [(mel (n_ref, 100), n_ref)] per sample. durations are then TOTAL frames, the map
              covers the total (prompt frames unknown = zero, the caller builds it), the unconditional branch drops
              the prompt (F5's own null branch), and only the frames after the prompt are returned"""
import torch

from . import paths

paths.setup()
from f5desc import sampler as S   # noqa: E402


def guide(vc, vu, w, *, apg=None, cfg_zero=False):
    """The guided velocity from the conditional / unconditional ones (no map term, no rescale)."""
    dims = tuple(range(1, vc.ndim))
    if cfg_zero:
        s = (vc * vu).sum(dim=dims, keepdim=True) / (vu * vu).sum(dim=dims, keepdim=True).clamp(min=1e-8)
        vu = s * vu
    d = vc - vu
    if apg is not None:
        unit = vc / vc.flatten(1).norm(dim=1).clamp(min=1e-8).view(-1, *([1] * (vc.ndim - 1)))
        par = (d * unit).sum(dim=dims, keepdim=True) * unit
        d = (d - par) + float(apg) * par
    return vc + w * d


def sample(model, chars_list, vmap, durations, desc_states, desc_mask, ctrl, seeds, *, nfe=32, w=2.0, w_map=0.0,
           sway=-1.0, x0=None, uncond_map=False, rescale=0.0, gi=None, apg=None, cfg_zero=0, refs=None,
           return_x0=False):
    """ctrl (b, n_max, C) maps (zero past each sample's length) -> list of mel (frames, 100) [, x0]."""
    dev = next(model.parameters()).device
    b = len(chars_list)
    text = S.text_ids(chars_list, vmap, dev)
    dur = torch.tensor(durations, device=dev)
    n = int(dur.max())
    mask = (torch.arange(n, device=dev)[None, :] < dur[:, None]) if b > 1 else None
    x = S.noise(durations, seeds, dev) if x0 is None else x0.clone()
    x_start = x.clone() if return_x0 else None
    t = S.timesteps(nfe, sway, dev)
    passes = 3 if w_map > 0 else 2
    T = torch.cat([text] * passes)
    Dm, Mm = torch.cat([desc_states] * passes), torch.cat([desc_mask] * passes)
    C = torch.cat([ctrl[:, :n].to(dev).float()] * passes)
    M = None if mask is None else torch.cat([mask] * passes)
    f, tr = torch.zeros(b, dtype=torch.bool, device=dev), torch.ones(b, dtype=torch.bool, device=dev)
    drop_text = torch.cat([f, tr] + ([f] if passes == 3 else []))
    drop_desc = torch.cat([f, tr] + ([f] if passes == 3 else []))
    drop_ctrl = torch.cat([f, f if uncond_map else tr] + ([tr] if passes == 3 else []))
    kw = {}
    if refs is not None:
        cond = torch.zeros(b, n, x.shape[-1], device=dev)
        for i, (m, n_ref) in enumerate(refs):
            assert n_ref < durations[i], f"sample {i}: duration {durations[i]} must exceed the prompt's {n_ref} frames"
            cond[i, :n_ref] = m[:n_ref].to(dev)
        kw = {"cond": torch.cat([cond] * passes), "drop_cond": torch.cat([f, tr] + ([f] if passes == 3 else []))}
    with torch.inference_mode():
        for i in range(len(t) - 1):
            if cfg_zero and i < int(cfg_zero):
                continue                                  # CFG-Zero*: zero velocity for the first steps
            X = torch.cat([x] * passes)
            v = model(X, T, t[i].expand(b * passes), M, Dm, Mm, drop_text, drop_desc, ctrl=C, drop_ctrl=drop_ctrl,
                      **kw).float()
            vc, vu = v[:b], v[b:2 * b]
            wi = w
            if gi is not None and float(t[i]) < float(gi[0]):
                wi = float(gi[1])
            g = guide(vc, vu, wi, apg=apg, cfg_zero=bool(cfg_zero))
            if passes == 3:
                g = g + w_map * (vc - v[2 * b:])
            if rescale > 0:
                dims = tuple(range(1, g.ndim))
                g = rescale * g * (vc.std(dim=dims, keepdim=True) / g.std(dim=dims, keepdim=True).clamp(min=1e-6)) \
                    + (1 - rescale) * g
            x = x + (t[i + 1] - t[i]) * g
    start = [0] * b if refs is None else [r[1] for r in refs]
    out = [x[i, start[i]:durations[i]] for i in range(b)]
    return (out, x_start) if return_x0 else out
