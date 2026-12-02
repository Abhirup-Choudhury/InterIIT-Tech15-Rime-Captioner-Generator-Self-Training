"""SYNTHETIC stand-in for the team's diagnostics/make_transforms.py: builds transform clips
with KNOWN inserted properties, plus a calibration manifest of true and false claims.
Use the team's real transform clips for the reported calibration; this file only lets the
pipeline run end to end on the demo set.

    python -m diagnostics.make_synthetic_transforms   # -> artifacts/transforms/manifest.jsonl

Manifest line: {"wav": path, "transcript": str, "claim": {...}, "check": "dsp"|"transcript",
                "truth": true|false}   (truth = the claim is really true for that clip)
"""
import json

import numpy as np

from configs import paths
from dsp.audio import write_wav

SR = 16000


def voice(dur, f0=180.0, seed=0):
    t = np.arange(int(dur * SR)) / SR
    ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.03 * np.sin(2 * np.pi * 4 * t))) / SR
    x = sum((0.2 / k) * np.sin(k * ph) for k in range(1, 30))
    return 0.5 * x + 0.003 * np.random.default_rng(seed).standard_normal(len(t))


def lowpass(x, khz):
    X = np.fft.rfft(x)
    X[np.fft.rfftfreq(len(x), 1 / SR) > khz * 1000] = 0
    return np.fft.irfft(X, len(x))


TRANSCRIPTS = [
    ("आज मौसम बहुत अच्छा है हम शाम को बाज़ार चलेंगे", ["mausam", "bazaar", "chalenge"], ["kitaab", "pustak", "samundar"]),
    ("इन्ही ठंडा पानी पीना चाहिए", ["thanda", "paani", "chahiye"], ["garam", "doodh", "machhli"]),
    ("இன்று காலை மழை பெய்தது", ["peythathu"], ["kadal", "puthagam", "vandi"]),
    ("நான் நாளை சென்னைக்கு போகிறேன்", ["chennaikku", "pogiren"], ["madurai", "kovil", "saapadu"]),
]


def main():
    d = paths.OUT_ROOT / "transforms"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(6):
        base = voice(3.0, 150 + 20 * i, seed=i)
        clean = d / f"clean_{i}.wav"
        write_wav(clean, base, SR)
        hum = d / f"hum_{i}.wav"
        write_wav(hum, base + 0.05 * np.sin(2 * np.pi * (50 if i % 2 else 60) * np.arange(len(base)) / SR), SR)
        clip = d / f"clip_{i}.wav"
        write_wav(clip, np.clip(base / np.abs(base).max() * 1.6, -1, 1), SR)
        nb = d / f"nb_{i}.wav"
        write_wav(nb, lowpass(base, 3.4), SR)
        sil = d / f"sil_{i}.wav"
        y = base.copy()
        y[SR:2 * SR] = 0.0
        write_wav(sil, y, SR)
        C = lambda note, **kw: dict({"atom": "unmapped", "value": "other", "note": note, "evidence": note}, **kw)
        rows += [
            {"wav": str(hum), "claim": C("channel: mains hum"), "check": "dsp", "truth": True},
            {"wav": str(clean), "claim": C("channel: mains hum"), "check": "dsp", "truth": False},
            {"wav": str(clip), "claim": C("channel: clipping on loud syllables"), "check": "dsp", "truth": True},
            {"wav": str(clean), "claim": C("channel: clipping on loud syllables"), "check": "dsp", "truth": False},
            {"wav": str(nb), "claim": C("channel: narrowband telephone band"), "check": "dsp", "truth": True},
            {"wav": str(clean), "claim": C("channel: narrowband telephone band"), "check": "dsp", "truth": False},
            {"wav": str(sil), "claim": C("other sounds: silence", start=1.1, end=1.9), "check": "dsp", "truth": True},
            {"wav": str(sil), "claim": C("other sounds: silence", start=0.1, end=0.9), "check": "dsp", "truth": False},
        ]
    for tr, present, absent in TRANSCRIPTS:
        for w in present:
            rows.append({"transcript": tr, "claim": C(f"speaker says the word '{w}'"), "check": "transcript", "truth": True})
        for w in absent:
            rows.append({"transcript": tr, "claim": C(f"speaker says the word '{w}'"), "check": "transcript", "truth": False})
    with open(d / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} calibration items to {d / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
