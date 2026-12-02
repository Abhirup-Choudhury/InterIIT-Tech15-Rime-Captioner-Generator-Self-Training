"""Label-preserving recording conditions. The same (kind, params, seed) goes on both clips of a pair."""
import hashlib
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt
from .audio import SR, active_mask, frame_rms_db
from .thresholds import TARGET_DBFS


def _rng(seed: int):
    return np.random.default_rng(seed)


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def mix_snr(y, noise, snr_db):
    return y + noise[: len(y)] * _rms(y) / _rms(noise) * 10 ** (-snr_db / 20)


def pink(n, rng):
    x = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n), 1.0 / n)
    return np.fft.irfft(x / np.sqrt(f), n)


def apply(y: np.ndarray, kind: str, p: float, seed: int) -> np.ndarray:
    r = _rng(seed)
    n = len(y)
    if kind == "white":
        out = mix_snr(y, r.standard_normal(n), p)
    elif kind == "pink":
        out = mix_snr(y, pink(n, r), p)
    elif kind == "hum":
        t = np.arange(n) / SR
        out = mix_snr(y, sum(np.sin(2 * np.pi * 50 * k * t + r.uniform(0, 6)) / k for k in (1, 2, 3, 5)), p)
    elif kind == "band":                               # p = upper cutoff in Hz
        out = sosfilt(butter(4, [300, p], "bandpass", fs=SR, output="sos"), y)
    elif kind == "reverb":                             # p = RT60 in seconds
        t = np.arange(int(p * SR)) / SR
        rir = r.standard_normal(len(t)) * np.exp(-6.9 * t / p)
        rir[0] = 1.0
        out = fftconvolve(y, rir)[:n]
        out = out * _rms(y) / _rms(out)
    elif kind == "mulaw":                              # p = bits
        q = 2 ** int(p) - 1
        m = np.sign(y) * np.log1p(255 * np.abs(y)) / np.log(256)
        m = np.round((m + 1) / 2 * q) / q * 2 - 1
        out = np.sign(m) * ((1 + 255) ** np.abs(m) - 1) / 255
    elif kind == "brown":
        out = mix_snr(y, np.cumsum(r.standard_normal(n)), p)
    elif kind == "clip":                               # p = drive in dB
        g = 10 ** (p / 20)
        out = np.clip(y * g, -0.5, 0.5) / g
    else:
        raise ValueError(kind)
    return np.clip(out, -1.0, 1.0)


BANK = [("white", 20), ("white", 12), ("pink", 18), ("pink", 10), ("hum", 18),
        ("band", 3400), ("band", 2600), ("reverb", 0.35), ("reverb", 0.7),
        ("mulaw", 8), ("mulaw", 6), ("clip", 8)]


def views_for(sentence_id: str, k: int = 2):
    """Deterministic: every clip of one sentence gets the same k conditions."""
    h = hashlib.sha256(sentence_id.encode()).digest()
    picks, seen = [], set()
    for b in h:
        i = b % len(BANK)
        if i not in seen:
            seen.add(i)
            picks.append((*BANK[i], int.from_bytes(h[:4], "big") + i))
        if len(picks) == k:
            break
    return picks


# Conditions never used for training: G3 uses them so flip rate is not measured on memorised conditions.
HELDOUT_BANK = [("brown", 16), ("white", 16), ("pink", 14), ("band", 3000),
                ("reverb", 0.5), ("mulaw", 7)]


def apply_view(y: np.ndarray, kind: str, p: float, seed: int) -> np.ndarray:
    """canonicalise -> augment -> rescale active speech to -26 dBFS, so level cannot leak."""
    out = apply(y, kind, p, seed)
    act = 10 ** (frame_rms_db(out)[active_mask(out)] / 10)
    rms = np.sqrt(act.mean()) if act.size else 1e-6
    return np.clip(out * (10 ** (TARGET_DBFS / 20) / max(rms, 1e-6)), -1.0, 1.0)


def heldout_views_for(sentence_id: str):
    """All HELDOUT_BANK conditions, seeded by sentence, so both clips of a sentence match."""
    h = hashlib.sha256(sentence_id.encode()).digest()
    return [(k, p, int.from_bytes(h[:4], "big") + i) for i, (k, p) in enumerate(HELDOUT_BANK)]
