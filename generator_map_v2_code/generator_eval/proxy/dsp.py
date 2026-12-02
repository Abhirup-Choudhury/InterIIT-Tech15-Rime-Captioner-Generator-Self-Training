"""Language-independent DSP features. numpy/scipy only, so nothing here needs a GPU."""
import numpy as np
from scipy.signal import find_peaks, get_window, medfilt
from .audio import SR, active_mask, frame_rms_db

F0_MIN, F0_MAX = 70.0, 500.0
NAMES = [
    "f0_range_st", "f0_std_st", "f0_delta_mean", "f0_delta_std", "f0_jump_rate",
    "voiced_frac", "voiced_run_s", "hnr_mean", "hnr_std",
    "rms_std", "rms_delta_mean", "mod_2_8_share", "mod_peak_hz",
    "pause_rate", "pause_mean_s", "pause_std_s", "pause_max_s",
    "beat_rate", "beat_cv", "beat_npvi",
    "centroid_mean", "centroid_std", "flatness_mean", "flatness_std", "hf_ratio_db",
    "flux_mean", "flux_spike", "click_rate", "zero_frac", "repeat_score",
]


def frames(y, n, hop):
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    k = 1 + (len(y) - n) // hop
    return y[np.arange(n)[None, :] + hop * np.arange(k)[:, None]]


def f0_track(y):
    """Normalised autocorrelation. Returns semitones re 100 Hz (nan = unvoiced) and strength."""
    n, hop = 640, 160
    win = get_window("hann", n)
    x = frames(y, n, hop) * win
    x = x - x.mean(axis=1, keepdims=True)
    size = 2 * n
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, size, axis=1)) ** 2, size, axis=1)[:, :n]
    wac = np.fft.irfft(np.abs(np.fft.rfft(win, size)) ** 2, size)[:n]
    nac = ac / (ac[:, :1] + 1e-12) / (wac / wac[0] + 1e-6)
    lo, hi = int(SR / F0_MAX), int(SR / F0_MIN)
    seg = nac[:, lo:hi]
    # Prefer the shortest lag close to the best peak: this removes octave-down errors.
    best = seg.max(axis=1, keepdims=True)
    lag = lo + np.argmax(seg >= 0.97 * best, axis=1)
    i = np.arange(len(lag))
    for _ in range(20):                      # climb to the local peak so the parabola is centred on it
        up = nac[i, np.minimum(lag + 1, hi - 1)] > nac[i, lag]
        lag = np.where(up, lag + 1, lag)
    y0, y1, y2 = nac[i, lag - 1], nac[i, lag], nac[i, np.minimum(lag + 1, nac.shape[1] - 1)]
    den = y0 - 2 * y1 + y2
    frac = np.divide(0.5 * (y0 - y2), den, out=np.zeros_like(den), where=np.abs(den) > 1e-9)
    strength = np.clip(y1, 0.0, 0.999)
    st = 12 * np.log2(SR / (lag + np.clip(frac, -1, 1)) / 100.0)
    voiced = (strength > 0.55) & (frame_rms_db(y, n, hop)[: len(st)] > -55)
    st = medfilt(np.where(voiced, st, -99.0), 5)
    return np.where(st > -98, st, np.nan), strength


def run_lengths(mask):
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def npvi(v):
    return float(np.mean(200 * np.abs(np.diff(v)) / (v[:-1] + v[1:] + 1e-9))) if len(v) > 1 else 0.0


def repeat_score(logspec):
    """Highest similarity between a 300 ms patch and an earlier one at least 500 ms away."""
    s = logspec[::2]                                  # 20 ms steps
    w, gap = 15, 25
    if len(s) < w + gap + 1:
        return 0.0
    p = np.stack([s[i:i + w].ravel() for i in range(0, len(s) - w, 5)])
    p = p - p.mean(axis=1, keepdims=True)
    p /= np.linalg.norm(p, axis=1, keepdims=True) + 1e-9
    sim = p @ p.T
    k = gap // 5
    return float(max((np.diag(sim, d).max() for d in range(k, len(p))), default=0.0))


def dsp_features(y: np.ndarray) -> np.ndarray:
    """y is canonical audio. Returns len(NAMES) floats."""
    dur = max(len(y) / SR, 1e-3)
    st, nac = f0_track(y)
    v = np.isfinite(st)
    hnr = 10 * np.log10(nac / (1 - nac + 1e-3) + 1e-6)
    if v.sum() > 5:
        sv = st[v]
        adj = v[1:] & v[:-1]
        d = np.diff(st)[adj]
        f0 = [np.percentile(sv, 95) - np.percentile(sv, 5), sv.std(), np.abs(d).mean(), d.std(),
              (np.abs(d) > 2).sum() / max(v.sum() * 0.01, 1e-3)]
        h = [hnr[v].mean(), hnr[v].std()]
    else:
        f0, h = [0.0] * 5, [0.0, 0.0]
    runs = run_lengths(v)
    f0 += [float(v.mean()), float(runs.mean() * 0.01) if len(runs) else 0.0] + h

    db = frame_rms_db(y)
    act = active_mask(y)
    ad = db[act] if act.any() else db
    env = 10 ** (db / 20)
    env = env - env.mean()
    ms = np.abs(np.fft.rfft(env * np.hanning(len(env)), 4096)) ** 2
    fq = np.fft.rfftfreq(4096, 0.01)
    band = (fq >= 2) & (fq <= 8)
    sub = (fq >= 0.5) & (fq <= 25)
    level = [ad.std(), np.abs(np.diff(ad)).mean() if len(ad) > 1 else 0.0,
             ms[band].sum() / (ms[sub].sum() + 1e-12), float(fq[band][np.argmax(ms[band])])]

    pauses = run_lengths(~act) * 0.01
    pauses = pauses[pauses >= 0.1]
    timing = [len(pauses) / dur, *(([pauses.mean(), pauses.std(), pauses.max()]) if len(pauses) else [0.0] * 3)]
    pk, _ = find_peaks(np.convolve(db, np.ones(5) / 5, "same"), distance=8, prominence=4)
    iv = np.diff(pk) * 0.01
    iv = iv[iv < 0.6]
    timing += [len(pk) / dur, iv.std() / (iv.mean() + 1e-9) if len(iv) else 0.0, npvi(iv)]

    n, hop = 512, 160
    w = np.hanning(n)
    sp = np.abs(np.fft.rfft(frames(y, n, hop) * w, axis=1)) + 1e-8
    fr = np.fft.rfftfreq(n, 1 / SR)
    m = min(len(act), len(sp))
    a = act[:m] if act[:m].any() else np.ones(m, bool)
    s = sp[:m][a]
    p = s ** 2
    cen = (p * fr).sum(1) / p.sum(1)
    flat = np.exp(np.log(p).mean(1)) / p.mean(1)
    hi = fr >= 4000
    hf = 10 * np.log10(p[:, hi].sum() / (p[:, ~hi].sum() + 1e-12) + 1e-12)
    lg = np.log(s[:, ::4])
    flux = np.abs(np.diff(lg, axis=0)).mean(1)
    fm = flux.mean() if len(flux) else 0.0
    spec = [cen.mean() / 1000, cen.std() / 1000, flat.mean(), flat.std(), hf,
            fm, np.percentile(flux, 99.5) / (np.median(flux) + 1e-9) if len(flux) else 0.0]

    dy = np.abs(np.diff(y))
    loc = np.convolve(np.abs(y), np.ones(160) / 160, "same")[1:] + 1e-4
    art = [(dy > 8 * loc).sum() / dur, float(np.mean(y == 0)), repeat_score(lg)]
    return np.nan_to_num(np.asarray(f0 + level + timing + spec + art, dtype=np.float32),
                         nan=0.0, posinf=0.0, neginf=0.0)
