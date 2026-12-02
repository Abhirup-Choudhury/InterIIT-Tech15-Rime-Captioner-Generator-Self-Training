"""Small DSP measurements used by the verifiers (7.3) and the sound-in-silence penalty (7.4).
Thresholds come from configs.rubric_config.DSP_CHECK. Everything is deterministic."""
import numpy as np

from configs import rubric_config as RC


def dbfs(x):
    if len(x) == 0:
        return -120.0
    r = float(np.sqrt(np.mean(x * x)))
    return 20.0 * np.log10(max(r, 1e-6))


def clip_fraction(x):
    if len(x) == 0:
        return 0.0
    return float(np.mean(np.abs(x) >= RC.DSP_CHECK["clip_level"]))


def _spectrum(x, sr):
    if len(x) < 256:
        return None, None
    n = 1 << int(np.ceil(np.log2(len(x))))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) + 1e-12
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    return freqs, 20.0 * np.log10(spec)


def hum_peak_db(x, sr):
    """Max over 50/60/100/120 Hz of (peak dB - 95th percentile of neighbouring band dB).
    Using a high percentile of the neighbours keeps random noise peaks near 0 dB."""
    freqs, db = _spectrum(x, sr)
    if freqs is None:
        return 0.0
    best = -99.0
    for f0 in (50.0, 60.0, 100.0, 120.0):
        pk = (freqs > f0 - 2) & (freqs < f0 + 2)
        nb = ((freqs > f0 - 25) & (freqs < f0 - 6)) | ((freqs > f0 + 6) & (freqs < f0 + 25))
        if pk.any() and nb.any():
            best = max(best, float(db[pk].max() - np.percentile(db[nb], 95)))
    return best


def rolloff_khz(x, sr, frac=0.995):
    freqs, db = _spectrum(x, sr)
    if freqs is None:
        return sr / 2000.0
    p = 10 ** (db / 10.0)
    c = np.cumsum(p) / p.sum()
    return float(freqs[np.searchsorted(c, frac)] / 1000.0)


def silent_regions(x, sr, frame_s=0.02, min_len_s=0.1):
    """[(start, end)] where frame level is below DSP_CHECK.silence_dbfs."""
    hop = max(1, int(frame_s * sr))
    out, cur = [], None
    for i in range(0, len(x), hop):
        quiet = dbfs(x[i:i + hop]) < RC.DSP_CHECK["silence_dbfs"]
        t = i / sr
        if quiet and cur is None:
            cur = t
        elif not quiet and cur is not None:
            if t - cur >= min_len_s:
                out.append((round(cur, 3), round(t, 3)))
            cur = None
    if cur is not None and len(x) / sr - cur >= min_len_s:
        out.append((round(cur, 3), round(len(x) / sr, 3)))
    return out
