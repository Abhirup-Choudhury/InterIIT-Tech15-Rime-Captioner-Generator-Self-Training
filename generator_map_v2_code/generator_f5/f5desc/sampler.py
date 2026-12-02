"""Sampling (F5 env).

zero_shot()   SPRING_F5 unchanged, through its own CFM.sample: "noref" (no reference audio, the audio-dropped
              state SPRING_F5 was trained with in 30% of steps) or "clone" (a reference clip + its transcript, F5's
              usual use). F5's defaults: 32 Euler steps, CFG strength 2 (text + audio dropped as the null branch), sway -1.
desc()        the description model (model.DescF5), our own Euler loop on F5's exact time grid:
                v = v(text, desc) + w * (v(text, desc) - v(no text, no desc)) + w_desc * (v(text, desc) - v(text, no desc))
              w = F5's CFG strength (default 2), w_desc = extra guidance on the description (0 = none: 2 passes per
              step; > 0: 3 passes). With the cross-attention at zero and w_desc = 0 this is exactly SPRING_F5's
              no-reference sampling (check.py). Optionally with a reference clip per sample (refs=): F5's cloning
              set-up (generator_f5_ref; its check compares it with SPRING_F5's own cloning).
finish()      mel -> Vocos 24 kHz waveform; a peak above 0.99 is scaled down to 0.99 (counted, never silent)."""
import numpy as np
import torch

from . import f5base


def timesteps(steps: int, sway: float | None, device, dtype=torch.float32):
    f5base.import_f5()
    from f5_tts.model.utils import get_epss_timesteps
    t = get_epss_timesteps(steps, device=device, dtype=dtype)
    if sway is not None:
        t = t + sway * (torch.cos(torch.pi / 2 * t) - 1 + t)
    return t


def noise(durations: list[int], seeds: list[int], device, dtype=torch.float32):
    """Per-sample noise from its own seed (the same draw as torch.manual_seed(seed); torch.randn(dur, 100))."""
    n = max(durations)
    out = torch.zeros(len(durations), n, f5base.N_MELS, device=device, dtype=dtype)
    for i, (d, s) in enumerate(zip(durations, seeds)):
        torch.manual_seed(int(s))
        out[i, :d] = torch.randn(d, f5base.N_MELS, device=device, dtype=dtype)
    return out


def text_ids(chars_list: list[list[str]], vmap: dict, device):
    f5base.import_f5()
    from f5_tts.model.utils import list_str_to_idx
    return list_str_to_idx(chars_list, vmap).to(device)


def finish(voc, mels: list, stats: dict) -> list[np.ndarray]:
    """mels (frames, 100) each -> float32 waveforms at 24 kHz."""
    out = []
    for m in mels:
        with torch.inference_mode():
            w = voc.decode(m.float().t().unsqueeze(0))[0].float().cpu().numpy()
        pk = float(np.abs(w).max()) if len(w) else 0.0
        if pk > 0.99:
            w = w * (0.99 / pk)
            stats["peak_scaled"] = stats.get("peak_scaled", 0) + 1
        out.append(w.astype(np.float32))
    return out


def zero_shot(cfm, chars_list, durations, seeds, *, refs=None, nfe=32, cfg=2.0, sway=-1.0):
    """-> list of mel (frames, 100) of the generated part. refs = [(mel (n, 100), ref_frames)] per sample, or None."""
    dev = cfm.device
    b = len(chars_list)
    if refs is None:
        cond = torch.zeros(b, 1, f5base.N_MELS, device=dev)
        lens = torch.zeros(b, dtype=torch.long, device=dev)
        no_ref = True
    else:
        n = max(r[0].shape[0] for r in refs)
        cond = torch.zeros(b, n, f5base.N_MELS, device=dev)
        for i, (m, _) in enumerate(refs):
            cond[i, :m.shape[0]] = m.to(dev)
        lens = torch.tensor([r[1] for r in refs], dtype=torch.long, device=dev)
        no_ref = False
    torch.manual_seed(int(seeds[0]))
    with torch.inference_mode():
        out, _ = cfm.sample(cond=cond, text=chars_list, duration=torch.tensor(durations, device=dev), lens=lens,
                            steps=nfe, cfg_strength=cfg, sway_sampling_coef=sway, no_ref_audio=no_ref)
    res = []
    for i in range(b):
        start = 0 if refs is None else refs[i][1]
        res.append(out[i, start:durations[i]].float())
    return res


def desc(model, chars_list, vmap, durations, desc_states, desc_mask, seeds, *, nfe=32, w=2.0, w_desc=0.0,
         sway=-1.0, x0=None, refs=None, start=None):
    """-> list of mel (frames, 100). durations already >= len(chars) + 1 (the caller enforces F5's rule).
    refs = None (no reference: the trained state) or [(mel (n_ref, 100), n_ref)] per sample: F5's cloning set-up,
    exactly as its CFM.sample builds it. durations are then TOTAL frames (reference + new speech), chars_list holds
    the reference transcript + the new text, and only the frames after the reference are returned. The guidance
    branches: conditional = text + description + reference; null = no text, no description, no reference (F5's own
    null branch drops text and audio); the w_desc branch = text + reference, no description.
    start = (template mels [(frames, 100)], t0): SDEdit. The Euler loop starts at time t0 (0 = noise, 1 = data) from
    x = (1 - t0) * noise + t0 * template instead of from pure noise, so the template's coarse structure (where speech
    and pauses are, the pitch contour, the loudness shape) survives and the model redraws the detail. durations must
    be the templates' frame counts. t0 = 0 is exactly the normal sampling (check.py)."""
    dev = next(model.parameters()).device
    b = len(chars_list)
    text = text_ids(chars_list, vmap, dev)
    dur = torch.tensor(durations, device=dev)
    n = int(dur.max())
    mask = (torch.arange(n, device=dev)[None, :] < dur[:, None]) if b > 1 else None
    x = noise(durations, seeds, dev) if x0 is None else x0.clone()
    t = timesteps(nfe, sway, dev)
    if start is not None:
        tmpl, t0 = start
        if t0 > 0:
            tm = torch.zeros_like(x)
            for i, m in enumerate(tmpl):
                assert m.shape[0] == durations[i], f"template {i}: {m.shape[0]} frames, duration {durations[i]}"
                tm[i, :m.shape[0]] = m.to(dev)
            x = (1 - t0) * x + t0 * tm
            t = torch.cat([torch.tensor([float(t0)], device=dev, dtype=t.dtype), t[t > t0]])
    passes = 3 if w_desc > 0 else 2
    T = torch.cat([text] * passes)
    Dm = torch.cat([desc_states] * passes)
    Mm = torch.cat([desc_mask] * passes)
    M = None if mask is None else torch.cat([mask] * passes)
    f, tr = torch.zeros(b, dtype=torch.bool, device=dev), torch.ones(b, dtype=torch.bool, device=dev)
    drop_text = torch.cat([f, tr] + ([f] if passes == 3 else []))
    drop_desc = torch.cat([f, tr] + ([tr] if passes == 3 else []))
    C = drop_cond = None
    if refs is not None:
        cond = torch.zeros(b, n, f5base.N_MELS, device=dev)
        for i, (m, n_ref) in enumerate(refs):
            assert n_ref < durations[i], f"sample {i}: duration {durations[i]} must exceed the reference's {n_ref} frames"
            cond[i, :n_ref] = m[:n_ref].to(dev)
        C = torch.cat([cond] * passes)
        drop_cond = torch.cat([f, tr] + ([f] if passes == 3 else []))
    with torch.inference_mode():
        for i in range(len(t) - 1):
            X = torch.cat([x] * passes)
            v = model(X, T, t[i].expand(b * passes), M, Dm, Mm, drop_text, drop_desc, cond=C, drop_cond=drop_cond).float()
            vc, vu = v[:b], v[b:2 * b]
            g = vc + w * (vc - vu)
            if passes == 3:
                g = g + w_desc * (vc - v[2 * b:])
            x = x + (t[i + 1] - t[i]) * g
    start = [0] * b if refs is None else [r[1] for r in refs]
    return [x[i, start[i]:durations[i]] for i in range(b)]
