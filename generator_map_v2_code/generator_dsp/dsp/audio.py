"""Audio helpers: wav io, the scorer's own measurement (describe_clip.analyse on the 16 kHz copy, as generator_eval does),
frame levels, room tone and crossfaded joins. Signals are mono float at the generator's rate (44.1 kHz)."""
import json
import os

import numpy as np
import soundfile as sf

from . import paths  # noqa: F401  (sys.path)
from core.measure import _jsonable
from vendors import describe_clip as dc


def load(path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y.mean(axis=1).astype(np.float64), int(sr)


def save(path, y: np.ndarray, sr: int) -> None:
    tmp = str(path) + ".tmp.wav"
    sf.write(tmp, np.clip(y, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    os.replace(tmp, path)


def to16(y: np.ndarray, sr: int) -> np.ndarray:
    """The 16 kHz copy the scorer measures (core.data.load_wav: describe_clip._resample)."""
    return dc._resample(y.astype(np.float32), int(sr))


def measure(y: np.ndarray, sr: int, text: str) -> dict:
    """describe_clip.analyse exactly as the scorer calls it (core.measure.measure_clip, without its disk cache)."""
    return json.loads(json.dumps(dc.analyse(to16(y, sr), int(sr), text), default=_jsonable))


def frames_db(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(frame times, dB re full scale) with the scorer's frames: 25 ms windows, 10 ms hop."""
    db = dc._frame_db(y, int(0.025 * sr), int(0.010 * sr))
    return np.arange(len(db)) * 0.010, db


def snr_db(y: np.ndarray, sr: int) -> float:
    """The scorer's voice-above-floor number (channel_room): p95 - p10 of the 16 kHz frame levels."""
    y16 = to16(y, sr)
    db = dc._frame_db(y16, 400, 160)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def shaped_noise(n: int, psd_f: np.ndarray, psd: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Random-phase noise of length n with the given power spectrum, unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    spec *= np.sqrt(np.interp(f, psd_f, psd, left=psd[0], right=psd[-1]))
    x = np.fft.irfft(spec, n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def room_tone(y: np.ndarray, sr: int, dur: float, rng: np.random.Generator) -> np.ndarray:
    """`dur` seconds of the clip's own background: noise with the spectrum and level of its quietest frames (never
    exact zeros, which the scorer would flag as a digital drop-out)."""
    from scipy.signal import welch
    n = max(1, int(round(dur * sr)))
    t, db = frames_db(y, sr)
    quiet = np.where(db <= np.percentile(db, 15))[0]
    hop, win = int(0.010 * sr), int(0.025 * sr)
    seg = np.concatenate([y[k * hop: k * hop + win] for k in quiet[:400]]) if len(quiet) else np.zeros(0)
    rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    rms = max(rms, 10 ** (-80 / 20))
    if len(seg) >= 2048 and rms > 10 ** (-75 / 20):
        f, p = welch(seg, fs=sr, nperseg=2048)
        x = shaped_noise(n, f, p + 1e-20, sr, rng)
    else:
        x = rng.standard_normal(n)
        x /= np.sqrt(np.mean(x ** 2)) + 1e-12
    return x * rms


def fade(n: int, sr: int, ms: float, up: bool = True) -> np.ndarray:
    k = min(n, max(1, int(sr * ms / 1000)))
    r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
    out = np.ones(n)
    if up:
        out[:k] = r
    else:
        out[n - k:] = r[::-1]
    return out


def concat(pieces: list[np.ndarray], sr: int, xf_ms: float = 10.0) -> np.ndarray:
    """Join pieces with an equal-power crossfade of xf_ms at every junction (no clicks at cuts)."""
    pieces = [p for p in pieces if len(p)]
    if not pieces:
        return np.zeros(0)
    out = pieces[0].copy()
    for p in pieces[1:]:
        k = min(int(sr * xf_ms / 1000), len(out) // 2, len(p) // 2)
        if k < 2:
            out = np.concatenate([out, p])
            continue
        th = np.linspace(0, np.pi / 2, k)
        mid = out[-k:] * np.cos(th) + p[:k] * np.sin(th)
        out = np.concatenate([out[:-k], mid, p[k:]])
    return out


def gain_curve(n: int, sr: int, regions: list[tuple[float, float, float]], ramp_ms: float = 30.0) -> np.ndarray:
    """Multiplicative gain: 1 everywhere, `g` (linear) inside each (t0, t1, g) region with raised-cosine ramps."""
    g = np.ones(n)
    k = max(1, int(sr * ramp_ms / 1000))
    for t0, t1, lin in regions:
        a, b = max(0, int(t0 * sr)), min(n, int(t1 * sr))
        if b <= a:
            continue
        w = np.zeros(n)
        w[a:b] = 1.0
        r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
        lo, hi = max(0, a - k), min(n, b + k)
        w[lo:a] = r[k - (a - lo):]
        w[b:hi] = r[::-1][:hi - b]
        g *= 1 + (lin - 1) * w
    return g
