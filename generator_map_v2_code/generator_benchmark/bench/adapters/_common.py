"""Helpers shared by several adapters."""
import numpy as np

from ..paths import MODELS


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def local_or_id(folder: str, hub_id: str) -> str:
    """The checkpoint folder under models/ if it exists (the normal case), else the hub id (downloads into the HF cache)."""
    p = MODELS / folder
    return str(p) if p.is_dir() else hub_id


def to_numpy(x) -> np.ndarray:
    """A waveform from a torch tensor / numpy array / list, as mono float32."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float32).squeeze()
    return x.mean(axis=0) if x.ndim > 1 else x


# Orpheus-style SNAC token layout shared by svara and indic-speak: 7 tokens per frame, codebooks of 4096, 3 SNAC levels.
SNAC_BASE = 128266


def snac_codes(ids: list[int], base: int = SNAC_BASE):
    """Flat LM token ids -> the 3 SNAC code tensors; stops at the first non-audio token. Raises ValueError if there is no frame."""
    import torch
    hi = base + 7 * 4096
    audio = []
    for t in ids:
        if not (base <= t < hi):
            break
        audio.append(t)
    n = len(audio) // 7
    if n == 0:
        raise ValueError("the model emitted no complete audio frame")
    a = np.array(audio[: n * 7], np.int32).reshape(n, 7) - (base + np.arange(7, dtype=np.int32) * 4096)
    a = a[np.all((a >= 0) & (a < 4096), axis=1)]
    if a.shape[0] == 0:
        raise ValueError("no in-range audio frame")
    c1 = np.empty(a.shape[0] * 2, np.int32)
    c1[0::2], c1[1::2] = a[:, 1], a[:, 4]
    c2 = np.empty(a.shape[0] * 4, np.int32)
    c2[0::4], c2[1::4], c2[2::4], c2[3::4] = a[:, 2], a[:, 3], a[:, 5], a[:, 6]
    return [torch.from_numpy(x.copy()).long().unsqueeze(0) for x in (a[:, 0], c1, c2)]
