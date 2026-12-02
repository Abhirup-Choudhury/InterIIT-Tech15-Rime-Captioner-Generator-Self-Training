"""Background noise: add a synthetic noise of the described kind at the described level.

The scorer reads the background from the quietest 15 % of frames: low-frequency share > 0.5 -> "a low hum or
rumble"; spectral centroid > 2 kHz and flat -> "a broadband hiss"; else "mixed background noise". The level is the
voice-to-floor ratio (p95 - p10 of frame levels): >= 35 dB "well below the voice", >= 20 "clearly audible",
below "close to the voice level"; or a stated dB value (+-6 dB). Kinds generated here:
  hiss   white noise, high-passed at 1 kHz
  hum    50 Hz mains harmonics (50/100/150/200 Hz) + low rumble (brown noise below 150 Hz)
  mixed  pink noise
Level targets sit on the quiet side of each class (40 / 30 / 15 dB; a stated value + 2 dB) so that pauses survive the
scorer's 30 dB speech threshold where possible. "Digital silence" gates the pauses to exact zero. A noisier take
cannot be cleaned: "less noise than measured" is counted, not attempted."""
import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from . import paths  # noqa: F401
from relevance.checks import has, is_negative, lab, parse_value
from .audio import frames_db, snr_db

LEVEL_SNR = {"well": 40.0, "audible": 30.0, "close": 15.0}


def make(kind: str, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "hiss":
        x = sosfilt(butter(2, 1000 / (sr / 2), "high", output="sos"), rng.standard_normal(n))
    elif kind == "hum":
        t = np.arange(n) / sr
        ph = rng.uniform(0, 2 * np.pi, 4)
        x = sum(amp * np.sin(2 * np.pi * f * t + p) for f, amp, p in zip((50, 100, 150, 200), (1, .6, .35, .2), ph))
        brown = np.cumsum(rng.standard_normal(n))
        brown = sosfilt(butter(2, 150 / (sr / 2), output="sos"), brown - np.mean(brown))
        x = x / np.sqrt(np.mean(x ** 2)) + 0.5 * brown / (np.sqrt(np.mean(brown ** 2)) + 1e-12)
    else:
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        spec[1:] /= np.sqrt(f[1:])
        spec[0] = 0
        x = np.fft.irfft(spec, n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def target(fails: list[dict]) -> tuple[str | None, float | None, str | None]:
    """(kind, voice-to-floor dB, special) from the failing background claims."""
    kind, snr, special = None, None, None
    for a in fails:
        l = lab(a).lower()
        src = (a.get("event_label") or l).lower()
        if a["atomic_id"] == "acoustic_silence" or has(l, "digital silence", "silent"):
            if not is_negative(l):
                special = "digital_silence"
            continue
        if is_negative(l):
            continue
        k = "hum" if has(src, "hum", "rumble") else "hiss" if has(src, "hiss") else "mixed" if has(l, "mixed", "noise") else None
        kind = kind or k
        if a.get("unit") == "dB" and (rng := parse_value(a.get("value"))):       # the checker's own level words
            snr = (rng[0] + rng[1]) / 2 + 2.0
        elif has(l, "close to"):
            snr = LEVEL_SNR["close"]
        elif has(l, "audible"):
            snr = snr or LEVEL_SNR["audible"]
        elif has(l, "below", "faint"):
            snr = snr or LEVEL_SNR["well"]
    return kind, snr, special


def apply(y, sr, m, fails, atomics, caps, rng):
    kind, snr_t, special = target(fails)
    if special == "digital_silence":
        t, db = frames_db(y, sr)
        gate = np.repeat((db > db.max() - 35).astype(float), int(0.010 * sr))[: len(y)]
        gate = np.pad(gate, (0, len(y) - len(gate)), constant_values=gate[-1] if len(gate) else 0)
        k = int(0.005 * sr)
        gate = np.convolve(gate, np.ones(k) / k, mode="same")
        gate[gate < 1e-3] = 0.0
        return y * gate, {"made": "digital silence"}
    if kind is None and snr_t is None:
        return None, {"skipped": "background label not understood"}
    kind = kind or "mixed"
    now = snr_db(y, sr)
    if snr_t is None:          # only the kind is stated: the new noise must dominate the quiet frames (6 dB over the floor)
        snr_t = float(min(max(now - 6.0, 25.0), 34.0))
    if now < snr_t - 3:
        return None, {"skipped": f"take already noisier ({now:.0f} dB) than wanted ({snr_t:.0f} dB)", "capped": 1}
    nz = make(kind, len(y), sr, rng)
    t, db = frames_db(y, sr)
    g = 10 ** ((np.percentile(db, 95) - snr_t) / 20)
    out = y
    for _ in range(4):                                   # the scorer's ratio, not the RMS, decides: iterate on it
        out = y + g * nz
        got = snr_db(out, sr)
        if abs(got - snr_t) < 1.0:
            break
        g *= 10 ** ((got - snr_t) / 20)
    return out, {"kind": kind, "snr_target_db": round(snr_t, 1), "snr_db": round(snr_db(out, sr), 1)}
