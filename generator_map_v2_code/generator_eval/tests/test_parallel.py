import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core import llm, settings
from core.parallel import cpu_map
from metrics import naturalness
from scoring import report, store
from tests.test_report import env  # noqa: F401  (fixture)
from vendors import describe_clip


def square(x, y):
    return x * x + y


def test_cpu_map_keeps_order():
    args = [(i, 1) for i in range(20)]
    assert cpu_map(square, args, workers=4) == cpu_map(square, args, workers=1) == [i * i + 1 for i in range(20)]


def test_parallel_run_equals_sequential(env, monkeypatch, tmp_path):
    items = env.items[:6]
    tables = {}
    for name, cpu, llm_workers in (("seq", 1, 1), ("par", 4, 8)):
        monkeypatch.setattr(settings, "CPU_WORKERS", cpu)
        monkeypatch.setattr(settings, "LLM_WORKERS", llm_workers)
        monkeypatch.setattr(settings, "CACHE_DIR", tmp_path / f"cache_{name}")      # both runs start cold
        run_dir = env.make_run(name, items, k=3, rejected={(2, 1)}, wrong={(1, 0)})
        rep = report.run(items, run_dir, "eval", "full")
        res = run_dir / "results"
        tables[name] = {t: store.read_table(res, t) for t in ("checks", "samples", "items")}
        tables[name]["report"] = (rep.points, rep.headline, rep.llm_usage["calls"], rep.status)
        tables[name]["features"] = store.read_features(res)
    seq, par = tables["seq"], tables["par"]
    for t in ("checks", "samples", "items", "report"):
        assert seq[t] == par[t], t
    assert seq["features"].keys() == par["features"].keys()
    for key in seq["features"]:
        for kind in ("dsp", "mhubert", "ecapa"):
            np.testing.assert_array_equal(seq["features"][key][kind], par["features"][key][kind])
    assert len(env.calls) == 2 * (6 * 3 - 1 - 1)          # full judges all 3 samples; 1 rejected, 1 broken


def test_budget_never_overshoots_in_parallel(tmp_path, monkeypatch):
    lock, calls = threading.Lock(), []

    def slow_call(s, system, user, audio_b64=None, json_out=True, kind="call"):
        time.sleep(0.05)
        with lock:
            calls.append(user)
        return {"checks": []}, 0.002
    monkeypatch.setattr(llm, "session", lambda: SimpleNamespace(log=[]))
    monkeypatch.setattr(describe_clip, "call", slow_call)
    monkeypatch.setitem(settings.LLM_COST_GUESS_USD, "judge", 0.003)   # the guarantee needs guess >= real cost
    budget, cache = llm.Budget(0.0101), llm.LocalCache()

    def one(i):
        try:
            return llm.cached_call("judge", "S", f"U{i}", None, f"k{i}", cache, budget, tmp_path / "raw.jsonl")
        except llm.BudgetExceeded:
            return "refused"
    threads = [threading.Thread(target=one, args=(i,)) for i in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert budget.spent <= 0.0101 and budget.exhausted and budget.reserved == pytest.approx(0.0)
    assert budget.usage["calls"] == len(calls) == 5          # 5 x $0.002 fits in $0.0101: the whole budget is used


def test_floor_same_for_any_worker_count_and_cached(monkeypatch):
    rng = np.random.default_rng(0)
    ref, pool = rng.standard_normal((300, 30)), np.arange(250)
    monkeypatch.setattr(settings, "CPU_WORKERS", 1)
    one = naturalness.floor_draws(ref, pool, 40, 64, seed=7)
    settings_cache = settings.CACHE_DIR
    monkeypatch.setattr(settings, "CACHE_DIR", settings_cache / "other")       # cold cache, 4 workers
    monkeypatch.setattr(settings, "CPU_WORKERS", 4)
    four = naturalness.floor_draws(ref, pool, 40, 64, seed=7)
    np.testing.assert_array_equal(one, four)
    assert len(one) == 64
    assert not np.array_equal(naturalness.floor_draws(ref, pool, 40, 64, seed=8), one)       # seed matters
    monkeypatch.setattr(naturalness, "_floor_chunk", lambda *a: pytest.fail("cached floor must not be recomputed"))
    np.testing.assert_array_equal(naturalness.floor_draws(ref, pool, 40, 64, seed=7), one)
