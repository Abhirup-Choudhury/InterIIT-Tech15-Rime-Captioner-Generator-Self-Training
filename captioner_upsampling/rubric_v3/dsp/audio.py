"""Minimal WAV I/O with the standard library + numpy (no soundfile needed)."""
import wave

import numpy as np


def read_wav(path):
    """WAV with the standard library; any other format (e.g. the rime22k FLAC files) through soundfile."""
    if not str(path).lower().endswith(".wav"):
        import soundfile as sf
        x, sr = sf.read(str(path), dtype="float64", always_2d=True)
        return x.mean(axis=1), int(sr)
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path, x, sr):
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 32767 / 32768.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32768.0).astype("<i2").tobytes())


def window(x, sr, start=None, end=None):
    a = 0 if start is None else max(0, int(start * sr))
    b = len(x) if end is None else min(len(x), int(end * sr))
    return x[a:b] if b > a else x[0:0]
