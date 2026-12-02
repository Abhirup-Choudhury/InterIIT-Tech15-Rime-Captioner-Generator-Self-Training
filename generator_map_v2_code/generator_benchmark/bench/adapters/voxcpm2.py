"""openbmb/VoxCPM2 Voice Design: the description goes in parentheses in front of the text, "(description)text"."""
import re

import numpy as np

from ._common import local_or_id
from .base import Adapter


class VoxCPM2Adapter(Adapter):
    name = "voxcpm2"
    uses_description = True

    def load(self):
        import torch
        from voxcpm import VoxCPM
        self.torch = torch
        self.model = VoxCPM.from_pretrained(local_or_id("voxcpm2", "openbmb/VoxCPM2"), load_denoiser=False)

    def synth(self, text, description, lang, k, seed, item_id):
        self.torch.manual_seed(seed)
        desc = re.sub(r"[()\[\]]", "", description)
        wav = self.model.generate(text=f"({desc}){text}", cfg_value=2.0, inference_timesteps=10)
        return np.asarray(wav, dtype=np.float32).squeeze(), int(self.model.tts_model.sample_rate)
