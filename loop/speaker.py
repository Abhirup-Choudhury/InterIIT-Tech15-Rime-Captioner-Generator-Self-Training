"""ECAPA speaker embeddings on the GPU (the model generator_eval/metrics/diversity.py uses, same weights, same call:
whole clip, not normalised). On the CPU it cost 1-3 s per clip; here about 30 ms, and the embeddings only feed the
voice-spread reward stream."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ECAPA = Path(__file__).resolve().parent.parent / "generator_map_v2_code" / "generator_eval" / "models" / "spkrec-ecapa-voxceleb"


class Speaker:
    def __init__(self, device):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        self.dev = str(device)
        self.m = EncoderClassifier.from_hparams(source=str(ECAPA), savedir=str(ECAPA),
                                                overrides={"pretrained_path": str(ECAPA)},
                                                run_opts={"device": self.dev}, local_strategy=LocalStrategy.NO_LINK)

    @torch.inference_mode()
    def embed(self, y16: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(np.ascontiguousarray(y16, dtype=np.float32))[None]
        return self.m.encode_batch(wav, normalize=False).squeeze().float().cpu().numpy()
