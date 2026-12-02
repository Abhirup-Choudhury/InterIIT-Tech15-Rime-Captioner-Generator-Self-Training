from types import SimpleNamespace

import numpy as np
import pytest

from core import settings
from metrics import naturalness
from proxy import dsp, embed, model
from scripts import build_reference
from tests.conftest import ROWS

D = len(dsp.NAMES)


def dist(rng, n, shift=None):
    x = rng.standard_normal((n, D))
    if shift:
        x[:, dsp.NAMES.index(shift)] += 3.0
    return x


def group(gen, ref, rng, n_draws=200, names=None):
    return naturalness.group_distance(gen, ref, np.arange(len(ref)), settings.N_MIN, n_draws, rng, names)


def test_same_distribution_ratio_near_1():
    rng = np.random.default_rng(1)
    r = group(dist(rng, 40), dist(rng, 400), rng)
    assert 0.8 < r["ratio"] < 1.25 and r["p_floor"] > 0.05


def test_shifted_f0_range_is_top_feature():
    rng = np.random.default_rng(2)
    r = group(dist(rng, 40, shift="f0_range_st"), dist(rng, 400), rng, names=dsp.NAMES)
    assert r["top_features"][0]["feature"] == "f0_range_st" and r["top_features"][0]["direction"] == "higher"
    assert r["ratio"] > 1.5 and r["p_floor"] == 0.0


def test_small_group_has_no_number():
    rng = np.random.default_rng(3)
    r = group(dist(rng, settings.N_MIN - 1), dist(rng, 400), rng)
    assert r["too_small"] and "distance" not in r and "ratio" not in r


def test_floor_at_group_n():
    rng = np.random.default_rng(4)
    ref = dist(rng, 600)
    f20 = group(dist(rng, 20), ref, rng, n_draws=100)["floor_median"]
    f80 = group(dist(rng, 80), ref, rng, n_draws=100)["floor_median"]
    assert f20 > f80


def test_floor_draws_only_from_pool():
    rng = np.random.default_rng(5)
    r = naturalness.group_distance(dist(rng, 30), dist(rng, 100), np.arange(10), settings.N_MIN, 50, rng)
    assert "floor_median" not in r and "pool too small" in r["note"]


def tiny_model(tmp_path, d_emb=6, lo=-2.0, hi=2.0):
    d = D + d_emb
    rng = np.random.default_rng(6)
    m = SimpleNamespace(kind="linear", mu=np.zeros(d, np.float32), sd=np.ones(d, np.float32), col_w=None,
                        pca=SimpleNamespace(mean_=np.zeros(d, np.float32), components_=np.eye(4, d, dtype=np.float32)),
                        coef=rng.standard_normal(4).astype(np.float32), T=0.9)
    path = tmp_path / "m.npz"
    model.save_model(m, path, extras={"alpha": 0.47, "dsp_lo": np.full(D, lo), "dsp_hi": np.full(D, hi)})
    return model.load_model(path)


def run(rng, k=3, d_emb=6, scale=1.0):
    return {f"d{i}": {"dsp": scale * rng.standard_normal((k, D)), "emb": rng.standard_normal((k, d_emb)).astype(np.float16),
                      "tags": {"lang": "hindi", "gender": "female" if i % 2 else "male"}} for i in range(4)}


def test_round_vs_round_swap_sums_to_1(tmp_path):
    rng = np.random.default_rng(7)
    a, b, m = run(rng), run(rng), tiny_model(tmp_path)
    ab, ba = naturalness.round_vs_round(a, b, m), naturalness.round_vs_round(b, a, m)
    for x, y in zip(ab["per_description"], ba["per_description"]):
        assert x["p_b_beats_a"] + y["p_b_beats_a"] == pytest.approx(1.0)
        assert x["score_diff"] == pytest.approx(-y["score_diff"], abs=1e-5)
    assert ab["overall"]["predicted_cmos"] == pytest.approx(0.47 * ab["overall"]["score_diff"])
    assert {t["tag"] for t in ab["per_tag"]} == {"lang=hindi", "gender=female", "gender=male"}


def test_out_of_range_rate(tmp_path):
    rng = np.random.default_rng(8)
    a, b = run(rng, scale=0.0), run(rng)
    b["d0"]["dsp"][:] = 0.0
    b["d0"]["dsp"][0, 5] = 9.0                       # one of three clips outside [-2, 2]
    r = naturalness.round_vs_round(a, b, tiny_model(tmp_path))
    d0 = r["per_description"][0]
    assert d0["out_of_range_a"] == 0.0 and d0["out_of_range_b"] == pytest.approx(1 / 3)


def test_reference_hash_detects_change(tmp_path):
    rng = np.random.default_rng(9)
    path = tmp_path / "reference_hindi.npz"
    t = {f: "x" for f in naturalness.FAMILIES}
    sha = naturalness.save_reference(path, ["a", "b"], [t, t], rng.standard_normal((2, D)), np.ones((2, 6)))
    ref = naturalness.load_reference(path)
    assert ref["meta"]["content_sha256"] == sha and ref["tags"].shape == (2, len(naturalness.FAMILIES))
    z = dict(np.load(path))
    z["dsp"] = z["dsp"] + 1
    np.savez(path, **z)
    with pytest.raises(RuntimeError, match="content_sha256"):
        naturalness.load_reference(path)


def test_tag_report_rows(tmp_path):
    rng = np.random.default_rng(10)
    n = 300
    tags = [dict({f: "x" for f in naturalness.FAMILIES}, gender="female" if i % 2 else "male") for i in range(n)]
    path = tmp_path / "ref.npz"
    naturalness.save_reference(path, [f"c{i}" for i in range(n)], tags, rng.standard_normal((n, D)),
                               rng.standard_normal((n, 6)))
    ref = naturalness.load_reference(path)
    gen = {("gender", "female"): {"dsp": rng.standard_normal((30, D)), "emb": rng.standard_normal((30, 6))},
           ("gender", "male"): {"dsp": rng.standard_normal((5, D)), "emb": rng.standard_normal((5, 6))},
           ("room", "dry"): {"dsp": rng.standard_normal((30, D)), "emb": rng.standard_normal((30, 6))}}
    rows = {r["tag"]: r for r in naturalness.tag_report(gen, ref, exclude_ids=["c1", "c3"])}
    assert rows["gender=female"]["n_ref"] == 150 and rows["gender=female"]["dsp_ratio"] is not None
    assert rows["gender=female"]["mhubert_ratio"] is not None
    assert rows["gender=male"]["dsp_too_small"] and "dsp_distance" not in rows["gender=male"]
    assert rows["room=dry"]["note"] == "no reference clips with this tag"


def test_clip_features_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(naturalness, "load_mhubert_once", lambda: (None, None))
    monkeypatch.setattr(embed, "embed_many", lambda clips, proc, net: calls.append(1) or np.ones((1, 4608), np.float16))
    t = np.arange(32000) / 16000
    y = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    f, e = naturalness.clip_features(y, 16000)
    f2, e2 = naturalness.clip_features(y, 16000)
    assert f.shape == (D,) and e.shape == (4608,) and len(calls) == 1
    np.testing.assert_array_equal(f, f2)


def test_build_reference_fixture_db(db, monkeypatch, tmp_cache):
    monkeypatch.setattr(settings, "DB_PATH", str(db))
    monkeypatch.setattr(build_reference.data, "load_gt_audio", lambda item: (np.zeros(16000, np.float32), 16000))
    monkeypatch.setattr(naturalness, "clip_features", lambda y, sr: (np.zeros(D, np.float32), np.zeros(8, np.float16)))
    build_reference.main(["--language", "hindi", "--n", "20"])
    ref = naturalness.load_reference(tmp_cache / "reference_hindi.npz")
    assert sorted(ref["clip_ids"]) == sorted(r["clip_id"] for r in ROWS if r["language"] == "hindi")
    with pytest.raises(SystemExit):
        build_reference.main(["--language", "hindi", "--n", "20"])           # exists, no --force
