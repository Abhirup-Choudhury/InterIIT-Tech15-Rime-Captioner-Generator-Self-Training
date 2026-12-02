"""mHuBERT-147 early-layer embeddings (SPEC 5.2) and the per-clip feature bundle."""
import numpy as np
import torch

from .audio import SR, canonicalise, raw_stats
from .augment import apply_view, heldout_views_for, views_for
from .dsp import dsp_features

REPO, LAYERS, HIDDEN = "utter-project/mHuBERT-147", (1, 2, 4), 768


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_mhubert(revision: str | None = None, *, path: str | None = None):
    """Returns (feature extractor, model). Asserts the sizes SPEC 5.2 assumes.
    `path`: a local folder holding the model files (then `revision` is not used)."""
    from transformers import AutoFeatureExtractor, AutoModel
    dev = get_device()
    src, revision = (path, None) if path else (REPO, revision)
    proc = AutoFeatureExtractor.from_pretrained(src, revision=revision)
    net = AutoModel.from_pretrained(src, revision=revision,
                                    dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    assert net.config.hidden_size == HIDDEN and net.config.num_hidden_layers >= max(LAYERS), net.config
    return proc, net


@torch.inference_mode()
def embed(batch: list[np.ndarray], proc, net, use_mask: bool = False) -> np.ndarray:
    """(n, 6 * hidden) float16: mean and std over time of layers 1, 2, 4. Zero-padded; mask is opt-in."""
    p = next(net.parameters())
    x = proc([b.astype(np.float32) for b in batch], sampling_rate=SR, padding=True, return_tensors="pt")
    iv = x.input_values.to(p.device, p.dtype)
    n = torch.tensor([len(b) for b in batch])
    am = (torch.arange(iv.shape[1])[None] < n[:, None]).long().to(p.device)
    hs = net(input_values=iv, attention_mask=am if use_mask else None, output_hidden_states=True).hidden_states
    frames = net._get_feat_extract_output_lengths(n).to(p.device)
    m = (torch.arange(hs[0].shape[1], device=p.device)[None] < frames[:, None]).unsqueeze(-1).float()
    cnt = m.sum(1).clamp(min=1)
    out = []
    for k in LAYERS:
        h = hs[k].float()
        mean = (h * m).sum(1) / cnt
        std = (((h - mean[:, None]) ** 2 * m).sum(1) / cnt).sqrt()
        out += [mean, std]
    return torch.cat(out, 1).cpu().numpy().astype(np.float16)


def embed_many(clips: list[np.ndarray], proc, net, batch_size: int = 1, use_mask: bool = False) -> np.ndarray:
    """Length-sorted batching; output keeps the input order."""
    order = np.argsort([len(c) for c in clips])
    out = [None] * len(clips)
    for i in range(0, len(clips), batch_size):
        idx = order[i:i + batch_size]
        for j, e in zip(idx, embed([clips[j] for j in idx], proc, net, use_mask)):
            out[j] = e
    return np.stack(out)


def check_batch_invariance(clips: list[np.ndarray], proc, net, batch_size: int = 8) -> dict:
    """Cosine of each clip's embedding when batched (padded, with or without mask) vs alone."""
    solo = embed_many(clips, proc, net, 1).astype(np.float32)
    rep = {}
    for name, mask in (("nomask", False), ("mask", True)):
        b = embed_many(clips, proc, net, batch_size, mask).astype(np.float32)
        cos = (solo * b).sum(1) / (np.linalg.norm(solo, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        rep[name] = dict(min_cos=float(cos.min()), mean_cos=float(cos.mean()))
    print("batch invariance (batch_size=%d):" % batch_size, rep)
    return rep


HELDOUT_VIEW0 = 3          # held-out condition i is stored as view 3 + i


def layer_slice(layers, hidden: int = HIDDEN) -> np.ndarray:
    """Columns of `emb` for the given layers (layout: mean, std per layer, in LAYERS order)."""
    return np.concatenate([np.arange(LAYERS.index(k) * 2 * hidden, (LAYERS.index(k) + 1) * 2 * hidden) for k in layers])


def featurise_cpu(y: np.ndarray, sr: int, sentence_id: str, heldout: bool = False) -> dict:
    """The CPU-only half of `featurise` (decode is the caller's job; canonicalise, augment, DSP are
    here): no embed_fn, so this is safe to run in a worker process. `views` (float32, for embedding)
    is included so the caller can batch-embed many clips together instead of one clip at a time."""
    c = canonicalise(y, sr)
    if heldout:
        views = [apply_view(c, k, p, s) for k, p, s in heldout_views_for(sentence_id)]
        ids = np.arange(HELDOUT_VIEW0, HELDOUT_VIEW0 + len(views), dtype=np.int8)
    else:
        views = [c] + [apply_view(c, k, p, s) for k, p, s in views_for(sentence_id)]
        ids = np.arange(len(views), dtype=np.int8)
    return dict(view=ids, dsp=np.stack([dsp_features(v) for v in views]),
                raw=np.tile(raw_stats(y, sr), (len(views), 1)), views=[v.astype(np.float32) for v in views])


def featurise(y: np.ndarray, sr: int, sentence_id: str, embed_fn, heldout: bool = False) -> dict:
    """Clean view plus the sentence's two recording conditions (views 0-2), or only the held-out
    conditions (views 3-8) when heldout=True. embed_fn(list of clips) -> (n, D)."""
    f = featurise_cpu(y, sr, sentence_id, heldout)
    views = f.pop("views")
    f["emb"] = embed_fn(views)
    return f
