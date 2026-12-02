"""Canonical audio: every clip passes through here before any feature is computed."""
from math import gcd
import numpy as np
from scipy.signal import resample_poly

SR = 16000


def to_16k_mono(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        y = resample_poly(y, SR // g, int(sr) // g)
    return y


def frame_rms_db(y: np.ndarray, frame: int = 320, hop: int = 160) -> np.ndarray:
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    n = 1 + (len(y) - frame) // hop
    c = np.concatenate(([0.0], np.cumsum(y ** 2)))
    idx = np.arange(n) * hop
    return 10 * np.log10((c[idx + frame] - c[idx]) / frame + 1e-12)


def active_mask(y: np.ndarray, floor_db: float = 30.0) -> np.ndarray:
    """True for 10 ms frames within floor_db of the clip's 95th percentile energy."""
    db = frame_rms_db(y)
    return db > np.percentile(db, 95) - floor_db


def canonicalise(y: np.ndarray, sr: int, max_s: float = 20.0) -> np.ndarray:
    """16 kHz mono, end silence trimmed to 100 ms, active speech at -26 dBFS."""
    y = to_16k_mono(y, sr)
    m = active_mask(y)
    if m.any():
        on = np.flatnonzero(m)
        a = max(0, on[0] * 160 - 1600)
        b = min(len(y), (on[-1] + 2) * 160 + 1600)
        y = y[a:b]
    y = y[: int(max_s * SR)]
    m = active_mask(y)
    act = 10 ** (frame_rms_db(y)[m] / 10)
    rms = np.sqrt(act.mean()) if act.size else 1e-6
    y = y * (10 ** (-26 / 20) / max(rms, 1e-6))
    return np.clip(y, -1.0, 1.0)


def raw_stats(y: np.ndarray, sr: int) -> np.ndarray:
    """Pre-cleanup duration (s), RMS (dB) and spectral centroid (kHz): baseline features only, never model input."""
    y = to_16k_mono(y, sr)
    pw = np.abs(np.fft.rfft(y)) ** 2
    cen = (pw * np.fft.rfftfreq(len(y), 1 / SR)).sum() / (pw.sum() + 1e-12) / 1000
    return np.array([len(y) / SR, 10 * np.log10(np.mean(y ** 2) + 1e-12), cen], dtype=np.float32)
