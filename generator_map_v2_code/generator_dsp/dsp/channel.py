"""Channel: the line or device the voice went through.

The scorer finds a channel cut-off as a cliff of >= 25 dB within about 1 kHz with nothing above it; below 4.5 kHz it
calls it "narrowband, telephone-like", above "band-limited"; no cliff = wideband (or "muffled" when a clean
recording has little energy above 3 kHz). Edits:
  phone / narrowband   down to 8 kHz, band-pass 300 Hz to the stated edge (default 3.4 kHz), G.711 mu-law 8-bit
                       companding, back up to the clip's rate
  band-limited at X    linear-phase low-pass with a sharp edge at X kHz (only measurable for 2.5-7.2 kHz)
  muffled              a gentle 4th-order low-pass at 1 kHz (no cliff)
  clipping             gain until 0.4 % of samples hit full scale, then hard clip
Wideband / "no band limit" on a wideband take needs nothing; un-limiting a limited take is impossible (counted)."""
import numpy as np
from scipy.signal import butter, fftconvolve, firwin, lfilter, resample_poly, sosfilt

from . import paths  # noqa: F401
from relevance.checks import has, is_negative, khz, lab


def phone(y, sr, upper_khz=3.4, lower_khz=0.3):
    from math import gcd
    g = gcd(sr, 8000)
    y8 = resample_poly(y, 8000 // g, sr // g)
    hi = min(3.9, upper_khz)
    y8 = lfilter(firwin(255, [lower_khz * 1000, hi * 1000], pass_zero=False, fs=8000), 1.0, y8)
    peak = np.max(np.abs(y8)) + 1e-12
    x = np.clip(y8 / peak * 0.9, -1, 1)
    mu = 255.0
    c = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    c = np.round(c * 127) / 127                                       # 8-bit code
    x = np.sign(c) * ((1 + mu) ** np.abs(c) - 1) / mu
    out = resample_poly(x * peak / 0.9, sr // g, 8000 // g)
    return out[: len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))


def lowpass_sharp(y, sr, fc_khz):
    h = firwin(2047, fc_khz * 1000, fs=sr)
    return fftconvolve(y, h, mode="same")


def apply(y, sr, m, fails, atomics, caps, rng=None):
    done = None
    for a in fails:
        aid, l = a["atomic_id"], lab(a)
        neg = is_negative(l) or has(l, "wideband", "full band", "full-band", "no band")
        if aid == "clipping" and not neg:
            g = 1.0
            for _ in range(12):
                if np.mean(np.abs(y * g) >= 0.99) >= 0.004:
                    break
                g *= 1.4
            return np.clip(y * g, -0.999, 0.999), {"made": "clipping", "gain": round(g, 2)}
        if neg:
            continue
        rng_k = khz(a)
        if aid == "phone_channel" or (aid == "bandwidth_limitation" and has(l, "narrowband", "telephone", "phone")):
            return phone(y, sr, rng_k[1] if rng_k else 3.4), {"made": "phone", "edge_khz": rng_k[1] if rng_k else 3.4}
        if aid in ("bandwidth_cutoff", "bandwidth_limitation") and done is None:
            fc = rng_k[1] if rng_k else 5.0
            if fc < 4.5:
                return phone(y, sr, fc), {"made": "narrowband", "edge_khz": fc}
            if fc <= 7.2:
                done = ("lowpass", fc)
        if aid == "muffling":
            return sosfilt(butter(4, 1000 / (sr / 2), output="sos"), y), {"made": "muffled"}
    if done:
        return lowpass_sharp(y, sr, done[1]), {"made": "band-limited", "edge_khz": done[1]}
    return None, {"skipped": "nothing this action can add (e.g. a cut-off at or above 7.2 kHz is not measurable)"}
