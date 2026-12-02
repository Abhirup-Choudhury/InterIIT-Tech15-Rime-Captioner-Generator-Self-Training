"""Indic Parler-TTS with classifier-free guidance on the description (generator_cfg/guide/sampler.py).

Environment: FT_MODEL_DIR = a merged checkpoint (default: the unchanged model), CFG_SCALE = the guidance scale
(required; 1.0 = plain sampling), CFG_UNCOND = the "no description" text (default ""). Not part of "all"."""
import os
import sys
from pathlib import Path

import numpy as np

from ..paths import MODELS
from .parler import ParlerAdapter

_CFG = Path(__file__).resolve().parents[3] / "generator_cfg"


class ParlerCFGAdapter(ParlerAdapter):
    name = "indic-parler-tts-cfg"
    batched = True

    def model_dir(self):
        d = os.environ.get("FT_MODEL_DIR")
        return Path(d) if d else MODELS / "indic-parler-tts"

    def load(self):
        super().load()
        if str(_CFG) not in sys.path:
            sys.path.insert(0, str(_CFG))
        from guide.sampler import Guided
        scale = os.environ.get("CFG_SCALE")
        if scale is None:
            raise RuntimeError("CFG_SCALE is not set (the guidance scale; 1.0 = plain sampling)")
        self.guided = Guided(self.model, self.dtok, float(scale), os.environ.get("CFG_UNCOND", ""))
        self.note = f"guidance scale {scale}, model {self.model_dir()}"

    def synth(self, text, description, lang, k, seed, item_id):
        return self.synth_batch(text, description, lang, [k], seed, item_id)[0]

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        self.torch.manual_seed(seed)
        n = len(ks)
        d = self.dtok([description] * n, return_tensors="pt", padding=True).to(self.dev)
        p = self.tok([text] * n, return_tensors="pt", padding=True).to(self.dev)
        out = self.guided.generate(d.input_ids, d.attention_mask, p.input_ids, p.attention_mask)
        wavs = out.sequences.float().cpu().numpy().reshape(n, -1)
        lens = np.asarray([int(x) for x in out.audios_length]).reshape(-1)
        return [(w[:max(l, 1)].astype(np.float32), int(self.model.config.sampling_rate)) for w, l in zip(wavs, lens)]
