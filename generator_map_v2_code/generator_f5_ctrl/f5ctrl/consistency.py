"""The consistency loss (ControlNet++, Li et al., ECCV 2024, adapted to flow matching on mel): measure the model's own
predicted clean mel and penalise disagreement with the map's KNOWN channels.

Predicted clean mel at flow time t: x1_hat = x_t + (1 - t) * v_hat (exact for the rectified-flow path, whose target
velocity is x1 - x0). It is only reliable near the data end, so the loss is applied to samples with t >= t_min.
Measured from x1_hat, all differentiable:
  energy   per frame: logsumexp over the mel bins (log amplitude, natural units; 1 nat ~ 8.7 dB)
  pitch    per frame: the frozen PitchNet (semitones re 100 Hz) and its voicing probability (a weight)
Terms (each a mean over the frames / spans it applies to, 0 when the map states nothing of that kind):
  pause     frames marked pause:  relu(E - (E_loud - pause_db)) ** 2          (quiet enough to count as a pause)
  speech    frames marked speech: relu((E_loud - speech_db) - E) ** 2          (not silent)
  loudness  spans marked quieter / louder: their mean energy vs the clip's speech mean, margin loud_db (hinge, squared)
  pitch     spans of one stated level: voiced-weighted mean pitch vs the target (Huber, 1 st)
  range     spans with a stated range: 2.56 x voiced-weighted std (~ p90 - p10 of a normal) vs the target (Huber)
  move      spans with a stated move / contour: mean of the last third minus the first third vs the signed size
            (Huber); a class without a size: rise > +1 st, fall < -1 st, level within +-1.5 st (hinge)
Version-2 maps add (each 0 unless its weight is set):
  pause_floor  silent pause frames (breath != +1): relu((E_loud - pause_floor_db) - E) ** 2  (not deader than real
               pauses: the version-1 model's pauses were digital silence, -81 dB vs -37..-51 in real speech)
  breath       breath frames (+1): energy inside the breath band [E_loud - 35 dB, E_loud - 12 dB] (two hinges)
E_loud = the 95th percentile of the REAL clip's frame energy (detached: a fixed reference level per clip).
Rate and onsets are not in the loss (no reliable differentiable measure); the flow loss and the map carry them."""
import torch
import torch.nn.functional as F

from . import maps

DB = 1 / 8.686                     # nats per dB of amplitude


def energy(mel: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(mel.float(), dim=-1)


def _runs(x: torch.Tensor):
    """runs of x != 0 in a 1-d tensor where the value stays constant -> [(a, b)] (python loop over change points)."""
    import numpy as np
    v = x.detach().float().cpu().numpy()
    if not v.any():
        return []
    cuts = np.flatnonzero(np.diff(v) != 0) + 1
    bounds = np.concatenate([[0], cuts, [len(v)]])
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if v[a] != 0]


def loss(x1_hat, x1, ctrl, mask, t, pitchnet, C: dict) -> tuple[torch.Tensor, dict]:
    """x1_hat / x1 (b, n, 100), ctrl (b, n, maps.C), mask (b, n) valid frames, t (b,) -> (scalar, parts)."""
    sel = (t >= float(C["t_min"])) & (ctrl.abs().sum((1, 2)) > 0)
    parts = {k: x1_hat.new_zeros(()) for k in ("pause", "speech", "loudness", "pitch", "range", "move",
                                                "pause_floor", "breath")}
    counts = {k: 0 for k in parts}
    if not bool(sel.any()):
        return x1_hat.new_zeros(()), {**{k: 0.0 for k in parts}, "samples": 0}
    xh, xr, cm, mk = x1_hat[sel].float(), x1[sel].float(), ctrl[sel].float(), mask[sel]
    E = energy(xh)
    with torch.no_grad():
        Er = energy(xr)
        loud = torch.stack([torch.quantile(Er[i][mk[i]], 0.95) for i in range(len(Er))])
    f0, vl = pitchnet(xh)
    w = torch.sigmoid(vl) * mk
    I = maps.IX
    pz = (cm[..., I["pause"]] > 0) & mk
    pq = pz & (cm[..., I["breath"]] <= 0) if cm.shape[-1] > maps.C else pz      # breath frames have their own band
    if bool(pq.any()):
        parts["pause"] = (F.relu(E - (loud[:, None] - C["pause_db"] * DB)) ** 2)[pq].mean()
        counts["pause"] = int(pq.sum())
    spm = (cm[..., I["speech"]] > 0) & mk
    if bool(spm.any()):
        parts["speech"] = (F.relu((loud[:, None] - C["speech_db"] * DB) - E) ** 2)[spm].mean()
        counts["speech"] = int(spm.sum())
    v2 = cm.shape[-1] > maps.C
    if v2:
        br = cm[..., I["breath"]]
        sil = pz & (br <= 0)
        if bool(sil.any()):
            parts["pause_floor"] = (F.relu((loud[:, None] - C.get("pause_floor_db", 55) * DB) - E) ** 2)[sil].mean()
            counts["pause_floor"] = int(sil.sum())
        bm = (br > 0) & mk
        if bool(bm.any()):
            lo, hi = loud[:, None] - 35 * DB, loud[:, None] - 12 * DB
            parts["breath"] = (F.relu(lo - E) ** 2 + F.relu(E - hi) ** 2)[bm].mean()
            counts["breath"] = int(bm.sum())
    acc = {k: [] for k in ("loudness", "pitch", "range", "move")}
    t2 = C.get("t_weight") == "t2"                  # generator_ablations: pitch terms weighted by t^2 (with a lower t_min)
    ts = t[sel].float()
    for i in range(len(cm)):
        tw = ts[i] ** 2 if t2 else 1.0
        n_before = {k: len(v) for k, v in acc.items()}
        sp_all = (cm[i, :, I["speech"]] > 0) | (cm[i, :, I["pause"]] == 0)
        sp_all = sp_all & mk[i]
        e_mean = (E[i] * sp_all).sum() / sp_all.sum().clamp(min=1)
        for a, b in _runs(cm[i, :, I["loud"]] * cm[i, :, I["loud_k"]]):
            d = E[i, a:b].mean() - e_mean
            want = float(cm[i, a, I["loud"]])
            acc["loudness"].append(F.relu(C["loud_db"] * DB - want * d) ** 2)
        for a, b in _runs(cm[i, :, I["pitch"]] * cm[i, :, I["pitch_k"]]):
            ww = w[i, a:b]
            if float(ww.sum()) < 3:
                continue
            m = (f0[i, a:b] * ww).sum() / ww.sum()
            acc["pitch"].append(F.huber_loss(m, 12 * cm[i, a, I["pitch"]], delta=1.0))
        for a, b in _runs(cm[i, :, I["range"]] * cm[i, :, I["range_k"]]):
            ww = w[i, a:b]
            if float(ww.sum()) < 10:
                continue
            m = (f0[i, a:b] * ww).sum() / ww.sum()
            sd = torch.sqrt(((f0[i, a:b] - m) ** 2 * ww).sum() / ww.sum() + 1e-6)
            acc["range"].append(F.huber_loss(2.56 * sd, 12 * cm[i, a, I["range"]], delta=1.0))
        cls = cm[i, :, I["rise"]] * 1 + cm[i, :, I["fall"]] * 2 + cm[i, :, I["level"]] * 3 + cm[i, :, I["move_k"]] * 4
        for a, b in _runs(cls):
            k = (b - a) // 3
            if k < 3:
                continue
            w1, w2 = w[i, a:a + k], w[i, b - k:b]
            if float(w1.sum()) < 2 or float(w2.sum()) < 2:
                continue
            d = (f0[i, b - k:b] * w2).sum() / w2.sum() - (f0[i, a:a + k] * w1).sum() / w1.sum()
            if cm[i, a, I["move_k"]] > 0:
                acc["move"].append(F.huber_loss(d, 12 * cm[i, a, I["move"]], delta=1.0))
            elif cm[i, a, I["rise"]] > 0:
                acc["move"].append(F.relu(1.0 - d) ** 2)
            elif cm[i, a, I["fall"]] > 0:
                acc["move"].append(F.relu(d + 1.0) ** 2)
            elif cm[i, a, I["level"]] > 0:
                acc["move"].append(F.relu(d.abs() - 1.5) ** 2)
        if t2:
            for k in ("pitch", "range", "move"):
                acc[k][n_before[k]:] = [x * tw for x in acc[k][n_before[k]:]]
    for k, v in acc.items():
        if v:
            parts[k] = torch.stack(v).mean()
            counts[k] = len(v)
    wts = C["weights"]
    total = sum(wts.get(k, 0.0) * parts[k] for k in parts)
    return total, {**{k: float(v) for k, v in parts.items()}, **{f"n_{k}": c for k, c in counts.items()}, "samples": int(sel.sum())}
