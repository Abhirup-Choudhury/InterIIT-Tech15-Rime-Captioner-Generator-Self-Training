"""What every model adapter looks like. A new model = one new file with a class like this and one line in adapters/__init__.py."""
import numpy as np


class Adapter:
    name = "base"
    uses_description = False      # does the model take the description (or only the text)?
    note = ""                     # shown in the log, e.g. "voice chosen by gender only"

    def load(self) -> None:
        """Load the weights (called once per worker process)."""
        raise NotImplementedError

    def synth(self, text: str, description: str, lang: str, k: int, seed: int, item_id: str) -> tuple[np.ndarray, int]:
        """One utterance. lang is 'hi' or 'ta'. k is the sample index (0..K-1); seed is reproducible per (model, item, k).
        Returns (mono float32 waveform in [-1, 1], sample rate)."""
        raise NotImplementedError

    batched = False               # True if synth_batch really generates the K samples in one forward pass (much faster)

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        """Several samples (indices ks) of one item. Returns a list of (waveform, sample rate), in the order of ks.
        Default: one after the other. Models that can batch override this (one generate call for all K samples)."""
        return [self.synth(text, description, lang, k, seed + k, item_id) for k in ks]

    def close(self) -> None:
        pass
