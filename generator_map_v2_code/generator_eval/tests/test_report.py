import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from core import data, llm, settings
from metrics import cer as cer_mod, diversity, naturalness
from metrics.tags import FAMILIES
from proxy import model as proxy_model
from scoring import report, store
from tests.conftest import ROWS
from vendors import describe_clip

D, EMB = 30, 8                                   # stub feature sizes


def speechlike(seconds, sr):
    t = np.arange(int(seconds * sr)) / sr
    y = sum(0.3 / k * np.sin(2 * np.pi * k * 170 * t) for k in range(1, 5)) * (np.sin(2 * np.pi * 3 * t) > -0.3)
    return y.astype(np.float32)


@pytest.fixture
def env(db, tmp_path, monkeypatch):
    """Items from the fixture database, a RUN_DIR, stubbed ASR / ECAPA / mHuBERT and a stub judge (every check yes)."""
    monkeypatch.setattr(settings, "DB_PATH", str(db))
    con = data.connect()
    items = [data.load_item(con, r["clip_id"]) for r in ROWS]
    hyp = {}                                      # sample length -> transcript the stub ASR returns

    def make_run(name, items, k, rejected=(), wrong=()):
        run_dir = tmp_path / "runs" / name
        for i, item in enumerate(items):
            text = data.reference_text(item["transcript"])
            for ki in range(k):
                sr = 16000 if (i, ki) in rejected else 24000
                secs = 2.0 + 0.003 * (i * 10 + ki) + (0.0005 if name == "r2" else 0)
                y = speechlike(secs, sr)
                (run_dir / item["clip_id"]).mkdir(parents=True, exist_ok=True)
                sf.write(run_dir / item["clip_id"] / f"{ki}.wav", y, sr)
                hyp[int(round(secs * 16000))] = "गलत" if (i, ki) in wrong else text
        return run_dir

    def transcribe(y, language):
        return min(hyp.items(), key=lambda kv: abs(kv[0] - len(y)))[1]
    seed = lambda y: np.random.default_rng(len(y))
    monkeypatch.setattr(cer_mod, "transcribe", transcribe)
    monkeypatch.setattr(diversity, "embed", lambda y: seed(y).standard_normal(192).astype(np.float32))
    monkeypatch.setattr(naturalness, "clip_features", lambda y, sr: (seed(y).standard_normal(D).astype(np.float32),
                                                                     seed(y).standard_normal(EMB).astype(np.float16)))
    calls = []

    def judge_call(s, system, user, audio_b64=None, json_out=True, kind="call"):
        calls.append(kind)
        ids = [c["id"] for c in json.loads(user)["checks"]]
        fixed = ["fixed.no_artefacts", "fixed.one_voice", "fixed.natural_timing", "fixed.events_real"]
        answers = [{"id": i, "answer": "yes", "why": "ok"} for i in ids + fixed]
        answers[-4]["answer"] = "no"                                     # no artefacts heard
        return {"checks": answers}, 0.002
    monkeypatch.setattr(llm, "session", lambda: SimpleNamespace(log=[]))
    monkeypatch.setattr(describe_clip, "call", judge_call)
    return SimpleNamespace(items=items, make_run=make_run, calls=calls)


def reference(n=150):
    rng = np.random.default_rng(0)
    tags = [dict({f: "unknown" for f in FAMILIES}, lang="hindi") for _ in range(n)]
    naturalness.save_reference(settings.CACHE_DIR / "reference_hindi.npz", [f"ref{i}" for i in range(n)], tags,
                               rng.standard_normal((n, D)), rng.standard_normal((n, EMB)))


def test_smoke_run_fixture(env):
    reference()
    run_dir = env.make_run("r1", env.items, k=3, rejected={(0, 2)}, wrong={(1, 1)})
    rep = report.run(env.items, run_dir, "eval", "smoke", ckpt_hash="ckpt-abc")
    res = run_dir / "results"
    assert rep.status == "complete" and rep.n_items == 20 and rep.k == 3 and rep.n_samples == 60
    assert rep.rejected_count == 1 and rep.ckpt_hash == "ckpt-abc" and rep.reference_hashes["hindi"]
    chosen = {i["clip_id"]: report.judged_samples(i["clip_id"], 3, 1) for i in env.items}
    unusable = {(env.items[0]["clip_id"], 2), (env.items[1]["clip_id"], 1)}      # rejected, broken
    assert len(env.calls) == sum((c, k) not in unusable for c, ks in chosen.items() for k in ks)  # smoke: 1 per item
    for f in ("manifest.json", "inputs.parquet", "checks.parquet", "samples.parquet", "items.parquet",
              "measurements.jsonl", "features.npz", "per_atomic.csv", "weak_areas.csv", "rejected.csv",
              "naturalness_by_tag.csv", "run_report.json"):
        assert (res / f).is_file(), f
    samples = {(s["clip_id"], s["k"]): s for s in store.read_table(res, "samples")}
    first, second = env.items[0]["clip_id"], env.items[1]["clip_id"]
    assert samples[(first, 2)]["rejected"] and samples[(first, 2)]["share_pess"] is None
    assert samples[(second, 1)]["broken"] is True
    assert all(s["judged"] == (s["k"] in chosen[c] and (c, s["k"]) not in unusable) for (c, _), s in samples.items())
    checks = store.read_table(res, "checks")
    assert all(c["note"] == "not judged (profile)" for c in checks if c["k"] not in chosen[c["clip_id"]]
               and c["route"] == "judge" and (c["clip_id"], c["k"]) not in unusable)
    assert all(c["met"] is False and c["route"] == "none" for c in checks if (c["clip_id"], c["k"]) == (second, 1)
               and c["note"] == "broken sample: not judged")
    assert len(store.read_features(res)) == 59 and sum(1 for _ in open(res / "measurements.jsonl")) == 59
    nat = (res / "naturalness_by_tag.csv").read_text()
    assert "lang=hindi" in nat and "no reference_tamil.npz" in nat


def test_run_report_matches_hand_check(env):
    items = env.items[:2]
    run_dir = env.make_run("r1", items, k=2)
    rep = report.run(items, run_dir, "eval", "dev")
    checks = store.read_table(run_dir / "results", "checks")
    met = sum(c["met"] is True for c in checks)
    assert rep.headline["relevance_pess"] == pytest.approx(met / len(checks))
    assert rep.points["relevance"] == pytest.approx(5 * met / len(checks))
    for item in items:
        mine = [c for c in checks if c["clip_id"] == item["clip_id"] and c["k"] == 0]
        sample = next(s for s in store.read_table(run_dir / "results", "samples")
                      if (s["clip_id"], s["k"]) == (item["clip_id"], 0))
        assert sample["share_pess"] == pytest.approx(sum(c["met"] is True for c in mine) / len(mine))
    assert rep.headline["cer_mean"] == pytest.approx(0.0) and rep.points["intelligibility"] == pytest.approx(1.0)
    method, rule = settings.HEADLINE_DIVERSITY
    count = rep.headline[f"diversity_count_{method}_{rule}"]
    assert count is not None and rep.points["diversity"] == pytest.approx(2 * count / 10)


def test_rescore_reproduces_run_report(env, monkeypatch):
    items = env.items[:3]
    run_dir = env.make_run("r1", items, k=2)
    report.run(items, run_dir, "eval", "smoke")
    res = run_dir / "results"
    before = (res / "run_report.json").read_bytes()
    monkeypatch.setattr(describe_clip, "call", lambda *a, **k: pytest.fail("rescore must not call the LLM"))
    monkeypatch.setattr(cer_mod, "transcribe", lambda *a: pytest.fail("rescore must not run ASR"))
    report.rescore(res)
    assert (res / "run_report.json").read_bytes() == before


def test_rescore_with_other_pass_rule(env, monkeypatch):
    items = env.items[:3]
    run_dir = env.make_run("r1", items, k=2)
    rep = report.run(items, run_dir, "eval", "dev")
    monkeypatch.setattr(diversity, "embed", lambda y: pytest.fail("no embedding on rescore"))
    monkeypatch.setattr(settings, "DIVERSITY_PASS_RULES", {"strict": 1.0, "0.8": 0.0})
    loose = report.rescore(run_dir / "results")
    assert loose.headline["diversity_count_single_0.8"] >= rep.headline["diversity_count_single_0.8"]
    assert all(s["passes"]["0.8"] for s in store.read_table(run_dir / "results", "samples"))


def test_mode_and_k_must_agree(env):
    run_dir = env.make_run("r1", env.items[:1], k=2)
    with pytest.raises(ValueError, match="train"):
        report.run(env.items[:1], run_dir, "train", "smoke")


def test_budget_exhausted_still_writes_store(env, monkeypatch):
    monkeypatch.setitem(settings.LLM_COST_GUESS_USD, "judge", 0.003)            # first call's guess > limit
    monkeypatch.setitem(settings.PROFILES, "smoke", {**settings.PROFILES["smoke"], "budget_usd": 0.0025})
    items = env.items[:2]
    run_dir = env.make_run("r1", items, k=2)
    rep = report.run(items, run_dir, "eval", "smoke")
    assert rep.status == "incomplete" and "budget" in rep.incomplete_reason and rep.unjudged_samples == 2
    checks = store.read_table(run_dir / "results", "checks")
    assert any(c["note"] == "budget exhausted" and c["met"] is None for c in checks)
    assert any(c["route"] == "dsp" and c["met"] is not None for c in checks) and env.calls == []
    monkeypatch.setitem(settings.PROFILES, "smoke", {**settings.PROFILES["smoke"], "budget_usd": 1.0})
    again = report.run(items, run_dir, "eval", "smoke")
    assert again.status == "complete" and again.unjudged_samples == 0 and len(env.calls) == 2


def test_out_of_credits_switches_llm_off(env, monkeypatch):
    def no_credits(*a, **k):
        raise RuntimeError("OpenRouter says the account is out of credits (add some at openrouter.ai)")
    monkeypatch.setattr(describe_clip, "call", no_credits)
    items = env.items[:2]
    rep = report.run(items, env.make_run("r1", items, k=2), "eval", "smoke")
    assert rep.status == "incomplete" and "credits" in rep.incomplete_reason and rep.unjudged_samples == 2


def test_compare_two_runs(env, tmp_path):
    items = env.items[:4]
    r1, r2 = env.make_run("r1", items, k=2), env.make_run("r2", items, k=2)
    report.run(items, r1, "eval", "smoke")
    report.run(items, r2, "eval", "smoke")
    d = D + EMB
    m = SimpleNamespace(kind="linear", mu=np.zeros(d, np.float32), sd=np.ones(d, np.float32), col_w=None,
                        pca=SimpleNamespace(mean_=np.zeros(d, np.float32), components_=np.eye(4, d, dtype=np.float32)),
                        coef=np.array([1, -1, 0.5, 0], np.float32), T=1.0)
    path = tmp_path / "tiny.npz"
    proxy_model.save_model(m, path, extras={"alpha": 0.47, "dsp_lo": np.full(D, -9.0), "dsp_hi": np.full(D, 9.0)})
    out = report.compare(r1, r2, model_path=path)
    assert out["n_items"] == 4 and out["round_vs_round"]["n_descriptions"] == 4 and out["warnings"] == []
    folder = r2 / "results" / "compare_r1"
    assert (folder / "round_vs_round.csv").is_file() and (folder / "compare_items.csv").is_file()


def test_dev_estimate_matches_full_when_judge_answers_agree(env, tmp_path, monkeypatch):
    """The stub judge answers alike for every sample, so copying judged siblings must reproduce the full run, while
    the raw pessimistic share of the dev run is pulled down by its unjudged samples."""
    items = env.items[:4]
    reps = {}
    for profile in ("dev", "full"):
        monkeypatch.setattr(settings, "CACHE_DIR", tmp_path / f"cache_{profile}")
        reps[profile] = report.run(items, env.make_run(profile, items, k=5), "eval", profile)
    dev, full = reps["dev"], reps["full"]
    assert dev.headline["judged_fraction"] == pytest.approx(0.4) and full.headline["judged_fraction"] == 1.0
    assert dev.headline["relevance_est"] == pytest.approx(full.headline["relevance_pess"])
    assert dev.headline["relevance_pess"] < full.headline["relevance_pess"]
    assert dev.points == pytest.approx(full.points)
    assert dev.headline["sibling_agreement"] == 1.0
