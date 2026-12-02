"""Speaker diversity (SPEC 9): ECAPA-TDNN embeddings and distinct-speaker counts over passing samples."""
import functools

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from core import settings

METHODS = ("single", "complete")  # single = connected components (fewest speakers); complete = most speakers


@functools.cache
def load_ecapa():
    """ECAPA from MODELS_DIR, files used in place (no Hub, no symlinks); CUDA if available, else CPU."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    d = settings.ECAPA_DIR
    if not (d / "hyperparams.yaml").is_file():
        raise FileNotFoundError(f"{d} has no model; run: python -m scripts.fetch_models --only ecapa")
    return EncoderClassifier.from_hparams(source=str(d), savedir=str(d), overrides={"pretrained_path": str(d)},
                                          run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
                                          local_strategy=LocalStrategy.NO_LINK)


def embed(y16k: np.ndarray) -> np.ndarray:
    """Whole-clip ECAPA embedding (192,), not normalised, as SpeechBrain's verify_batch uses it."""
    import torch
    wav = torch.from_numpy(np.ascontiguousarray(y16k, dtype=np.float32))[None]
    with torch.inference_mode():
        e = load_ecapa().encode_batch(wav, normalize=False)
    return e.squeeze().float().cpu().numpy()


def count_speakers(emb: np.ndarray, threshold: float, method: str) -> int:
    """Distinct speakers: clusters whose members are the same speaker (cosine >= threshold) under `method` linkage."""
    n = len(emb)
    if n <= 1:
        return n
    z = linkage(np.asarray(emb, dtype=np.float64), method=method, metric="cosine")
    return int(fcluster(z, t=1 - threshold, criterion="distance").max())


def diversity(samples: list[dict], pass_rule: str) -> dict | None:
    """One description's K samples ({"share", "emb"}; share = the sample's relevance share) -> counts and points;
    None when K = 1."""
    k = len(samples)
    if k < 2:
        return None
    floor = settings.DIVERSITY_PASS_RULES[pass_rule]
    passing = [s["emb"] for s in samples if s["share"] is not None and s["share"] >= floor]
    out = {"pass_rule": pass_rule, "k": k, "n_pass": len(passing)}
    for method in METHODS:
        c = count_speakers(np.array(passing), settings.ECAPA_THRESHOLD, method)
        out[f"count_{method}"] = c
        out[f"points_{method}"] = 2 * c / k                     # PS formula: 2 x count / K
        out[f"points_{method}_minus1"] = 2 * max(0, c - 1) / (k - 1)  # one voice scores 0
    return out
