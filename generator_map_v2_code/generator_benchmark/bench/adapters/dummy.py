"""A fake model for testing the pipeline (generation, resume, evaluation) without any weights: a few seconds of
speech-like noise. Not a benchmark candidate."""
import numpy as np

from .base import Adapter


class DummyAdapter(Adapter):
    name = "dummy"
    uses_description = False

    def load(self):
        pass

    def synth(self, text, description, lang, k, seed, item_id):
        rng = np.random.default_rng(seed)
        sr = 24000
        n = int(sr * min(8.0, 0.08 * len(text) + 1.0))
        t = np.arange(n) / sr
        f0 = 120 + 40 * rng.random()
        y = 0.2 * np.sin(2 * np.pi * f0 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.5 * t)) + 0.01 * rng.standard_normal(n)
        return y.astype(np.float32), sr
