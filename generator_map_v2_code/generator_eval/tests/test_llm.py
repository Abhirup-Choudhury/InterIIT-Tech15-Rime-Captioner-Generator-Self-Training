import json

import pytest

from core import llm, settings
from vendors import describe_clip


class FakeSession:
    def __init__(self):
        self.log = []


@pytest.fixture
def fake(monkeypatch):
    """describe_clip.call replaced by a recorder; returns the list of calls made."""
    calls, s = [], FakeSession()
    monkeypatch.setattr(llm, "session", lambda: s)

    def call(sess, system, user, audio_b64=None, json_out=True, kind="call"):
        calls.append({"system": system, "user": user, "audio": audio_b64, "kind": kind})
        sess.log.append({"kind": kind, "tokens_in": 1200, "tokens_out": 80, "cost_usd": 0.001})
        return {"checks": []}, 0.001
    monkeypatch.setattr(describe_clip, "call", call)
    return calls


def test_cache_hit_costs_nothing_and_does_not_call(fake, tmp_path, monkeypatch):
    cache, budget = llm.LocalCache(), llm.Budget(1.0)
    key = llm.cache_key("m", "pv", "audio", {"x": 1})
    assert llm.cached_call("judge", "S", "U", "QUJD", key, cache, budget, tmp_path / "raw.jsonl") == {"checks": []}
    monkeypatch.setattr(describe_clip, "call", lambda *a, **k: pytest.fail("cache hit must not call"))
    spent = budget.spent
    assert llm.cached_call("judge", "S", "U", "QUJD", key, cache, budget, tmp_path / "raw.jsonl") == {"checks": []}
    assert budget.spent == spent and budget.usage["cache_hits"] == 1 and budget.usage["calls"] == 1
    assert len(fake) == 1 and budget.usage["tokens_in"] == 1200


def test_cache_key_depends_on_every_part():
    base = ("m", "pv", "a", {"u": 1})
    keys = {llm.cache_key(*base), llm.cache_key("m2", *base[1:]), llm.cache_key("m", "pv2", "a", {"u": 1}),
            llm.cache_key("m", "pv", "b", {"u": 1}), llm.cache_key("m", "pv", "a", {"u": 2})}
    assert len(keys) == 5


def test_budget_raises_at_limit(fake, tmp_path, monkeypatch):
    monkeypatch.setitem(settings.LLM_COST_GUESS_USD, "judge", 0.003)
    budget = llm.Budget(0.0025)                      # guess 0.003 for the first judge call > limit
    with pytest.raises(llm.BudgetExceeded):
        llm.cached_call("judge", "S", "U", None, "k0", llm.LocalCache(), budget, tmp_path / "raw.jsonl")
    assert fake == []
    budget = llm.Budget(0.0045)                      # after one 0.003-guess call costing 0.001, estimate = 0.001
    cache = llm.LocalCache()
    for i in range(3):
        llm.cached_call("judge", "S", "U", None, f"k{i}", cache, budget, tmp_path / "raw.jsonl")
    with pytest.raises(llm.BudgetExceeded):
        for i in range(3, 10):
            llm.cached_call("judge", "S", "U", None, f"k{i}", cache, budget, tmp_path / "raw.jsonl")
    assert budget.spent <= 0.0045 and len(fake) == 4


def test_unlimited_budget():
    llm.Budget(None).reserve("judge")


def test_failure_returns_none_and_is_not_cached(fake, tmp_path, monkeypatch):
    def broken(*a, kind="call", **k):
        raise RuntimeError(f"{kind}: JSONDecodeError: Expecting value")
    monkeypatch.setattr(describe_clip, "call", broken)
    cache, budget = llm.LocalCache(), llm.Budget(1.0)
    assert llm.cached_call("judge", "S", "U", None, "k", cache, budget, tmp_path / "raw.jsonl") is None
    assert cache.get("k") is None and budget.usage["failures"] == 1


def test_fatal_error_propagates(fake, tmp_path, monkeypatch):
    def no_credits(*a, **k):
        raise RuntimeError("OpenRouter says the account is out of credits (add some at ...)")
    monkeypatch.setattr(describe_clip, "call", no_credits)
    with pytest.raises(RuntimeError, match="credits"):
        llm.cached_call("judge", "S", "U", None, "k", llm.LocalCache(), llm.Budget(1.0), tmp_path / "raw.jsonl")


def test_raw_log_has_no_audio(fake, tmp_path):
    audio = "UklGRgAAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQ" * 50
    raw = tmp_path / "raw.jsonl"
    llm.cached_call("judge", "S", "U", audio, "k", llm.LocalCache(), llm.Budget(1.0), raw)
    lines = [json.loads(l) for l in raw.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["reply"] == {"checks": []} and lines[0]["tokens_out"] == 80
    assert audio[:40] not in raw.read_text()


def test_judge_uses_describe_request_settings():
    assert llm.model_of("judge") == describe_clip.MODEL
    assert llm.model_of("convert") == describe_clip.CONVERT_MODEL
