"""Room: convolve the voice with a synthetic room impulse response of the described size / decay.

The scorer measures how fast the level falls after each phrase end (ms per 20 dB of decay): <= 60 dry, <= 140 short
room tail, above = reverberant; it measures only on clean audio (voice >= 30 dB above the floor), so the room goes on
before the noise. Targets: short room -> 100 ms per 20 dB (RT60 0.3 s), reverberant -> 220 ms (RT60 0.66 s), a stated
decay value -> that value. The impulse response is exponentially decaying noise (with a 7 kHz air roll-off) after a
direct path; up to 3 tries adjust RT60 until the scorer's class matches. Removing a room ("dry" wanted on a
reverberant take) is not possible and is counted."""
import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

from . import paths  # noqa: F401
from relevance.checks import lab, parse_value, room_label_class, room_of
from .audio import measure

TARGET_T20 = {"short": 100.0, "reverberant": 220.0}


def rir(sr: int, rt60: float, drr_db: float, rng: np.random.Generator) -> np.ndarray:
    n = int(sr * max(0.25, 1.3 * rt60))
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.908 * t / rt60)
    tail[: int(0.004 * sr)] = 0.0
    b, a = butter(1, 7000 / (sr / 2))
    tail = lfilter(b, a, tail)
    tail *= np.sqrt(1.0 / (10 ** (drr_db / 10) * np.sum(tail ** 2) + 1e-20))
    h = tail.copy()
    h[0] += 1.0
    return h


def _render(y, sr, rt60, drr, rng):
    w = fftconvolve(y, rir(sr, rt60, drr, rng))[: len(y) + int(0.4 * sr)]
    return w * (np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(w[: len(y)] ** 2)) + 1e-12))


def apply(y, sr, m, fails, atomics, caps, rng):
    want, t20 = None, None
    for a in fails:
        v = parse_value(a.get("value")) if a["atomic_id"] == "reverberation_decay" else None
        if v and a.get("unit") in ("ms", None):
            t20 = (v[0] + v[1]) / 2
            want = "short" if t20 <= 140 else "reverberant"
            break
        c = room_label_class(lab(a))
        if c:
            want = c
    if want is None:
        return None, {"skipped": "room label not understood"}
    if want == "dry":
        return None, {"skipped": "dry wanted: reverberation cannot be removed", "capped": 1}
    t20 = t20 or TARGET_T20[want]
    rt60, drr = 3 * t20 / 1000, (3.0 if want == "short" else -2.0)
    text = ""
    for attempt in range(3):
        out = _render(y, sr, rt60, drr, rng)
        m2 = measure(out, sr, text)
        got = m2.get("room")
        if got is None:
            return out, {"want": want, "rt60_s": round(rt60, 2), "note": "room not measurable after (noisy)"}
        if room_of(got) == want:
            return out, {"want": want, "rt60_s": round(rt60, 2), "tries": attempt + 1}
        rt60 *= 1.4 if (want == "reverberant" or room_of(got) == "dry") else 0.7
    return out, {"want": want, "rt60_s": round(rt60, 2), "tries": 3, "note": "class not reached"}
