import numpy as np
import pytest

from core import measure
from metrics import diversity

RNG = np.random.default_rng(0)


def cluster(axis: int, n: int = 3, dim: int = 8) -> list[np.ndarray]:
    base = np.eye(dim)[axis]
    return [base + 0.05 * RNG.standard_normal(dim) for _ in range(n)]


def test_bridge_single_vs_complete():
    a, b, c = cluster(0), cluster(1), cluster(2)
    bridge = np.eye(8)[0] + 0.6 * np.eye(8)[1]      # cosine ~0.86 with a, ~0.51 with b, ~0 with c
    emb = np.array(a + b + c + [bridge])
    assert diversity.count_speakers(emb, 0.25, "single") == 2
    assert diversity.count_speakers(emb, 0.25, "complete") == 3


def test_count_speakers_small():
    assert diversity.count_speakers(np.empty((0, 8)), 0.25, "single") == 0
    assert diversity.count_speakers(np.ones((1, 8)), 0.25, "complete") == 1


def samples(shares: list, embs: list) -> list[dict]:
    return [{"share": s, "emb": e} for s, e in zip(shares, embs)]


def test_zero_passing_count_0():
    d = diversity.diversity(samples([0.5, 0.2, None], cluster(0)), "0.8")
    assert d["n_pass"] == 0 and d["count_single"] == 0 and d["count_complete"] == 0
    assert d["points_single"] == 0 and d["points_single_minus1"] == 0


def test_k1_none():
    assert diversity.diversity(samples([1.0], cluster(0, n=1)), "strict") is None


def test_pass_rules_strict_vs_08():
    embs = [np.eye(8)[i] for i in range(4)]
    s = samples([1.0, 0.9, 0.8, None], embs)
    assert diversity.diversity(s, "strict")["n_pass"] == 1
    assert diversity.diversity(s, "0.8")["n_pass"] == 3


def test_both_formulas():
    embs = cluster(0, 4) + cluster(1, 3) + cluster(2, 3)          # K = 10, three voices
    d = diversity.diversity(samples([1.0] * 10, embs), "strict")
    assert d["count_single"] == d["count_complete"] == 3
    assert d["points_single"] == pytest.approx(2 * 3 / 10)
    assert d["points_single_minus1"] == pytest.approx(2 * 2 / 9)
    one_voice = diversity.diversity(samples([1.0] * 10, cluster(0, 10)), "strict")
    assert one_voice["points_single"] == pytest.approx(0.2) and one_voice["points_single_minus1"] == 0


def test_embed_clip_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(diversity, "embed", lambda y: calls.append(1) or np.arange(192, dtype=np.float32))
    y = np.zeros(1600, np.float32)
    first = measure.embed_clip(y)
    np.testing.assert_array_equal(measure.embed_clip(y), first)
    assert len(calls) == 1
