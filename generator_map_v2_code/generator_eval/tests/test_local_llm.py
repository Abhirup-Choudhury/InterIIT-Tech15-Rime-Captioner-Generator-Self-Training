"""The local-model backend: no network, no weights. local_llm.generate is replaced by a canned reply."""
import json

import numpy as np
import pytest

from core import llm, local_llm, settings
from relevance import judge
from relevance.checks import check
from relevance.claims import flatten
from tests.conftest import ROWS
from vendors import describe_clip

M1 = json.loads(ROWS[0]["measure_json"])
JUDGED = [a for a in flatten(json.loads(ROWS[0]["claims_json"])) if check(a, M1).route == "judge"]
Y = np.zeros(16000, np.float32)


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.setattr(settings, "LLM_BACKEND", "local")
    monkeypatch.setattr(llm, "_THREAD", __import__("threading").local())


def reply_for(checks, answer="yes"):
    ids = [c["check_id"] for c in checks] + [f"fixed.{n}" for n in judge.FIXED_NAMES]
    return json.dumps({"checks": [{"id": i, "answer": answer, "why": "ok"} for i in ids]})


def test_judge_through_local_backend(monkeypatch, tmp_path):
    sent = []

    def generate(system, user, audio_b64, max_new):
        sent.append((system, audio_b64, max_new))
        return "```json\n" + reply_for(JUDGED) + "\n```", 1800, 300
    monkeypatch.setattr(local_llm, "generate", generate)
    monkeypatch.setattr(describe_clip, "call", lambda *a, **k: pytest.fail("hosted call used"))
    budget = llm.Budget(0.0001)                                  # a tiny limit must not matter: local is free
    res, cached = judge.judge_sample(Y, "नमस्ते", JUDGED, llm.LocalCache(), budget, tmp_path / "raw.jsonl")
    assert not cached and all(r.met is True for r in res) and len(res) == len(JUDGED) + 4
    assert budget.limit is None and budget.report()["spent_usd"] == 0 and budget.exhausted is None
    assert budget.usage["tokens_in"] == 1800 and sent[0][0] == judge.prompt() and sent[0][2] == 1500
    _, cached2 = judge.judge_sample(Y, "नमस्ते", JUDGED, llm.LocalCache(), budget, tmp_path / "raw.jsonl")
    assert cached2 and len(sent) == 1                            # second identical call is a cache hit


def test_model_is_in_the_cache_key(monkeypatch):
    a = llm.model_of("judge")
    monkeypatch.setattr(settings, "LOCAL_LLM_ID", "Qwen/Qwen2-Audio-7B-Instruct")
    assert a.startswith("Qwen/Qwen2.5-Omni-7B@") and llm.model_of("judge") != a


def test_unreadable_reply_retries_once_then_fails_softly(monkeypatch, tmp_path):
    replies, sizes = iter(["no json here", "still none"]), []

    def generate(system, user, audio_b64, max_new):
        sizes.append(max_new)
        return next(replies), 10, 5
    monkeypatch.setattr(local_llm, "generate", generate)
    res, _ = judge.judge_sample(Y, "x", JUDGED, llm.LocalCache(), llm.Budget(None), tmp_path / "raw.jsonl")
    assert sizes == [1500, 3000]                                 # the retry has twice the room
    assert all(r.met is None and r.note == "judge call failed" for r in res)


def test_truncated_reply_keeps_complete_entries():
    cut = '{"checks": [{"id": "a", "answer": "yes", "why": "ok"}, {"id": "b", "answer": "no", "why": "x"}, {"id": "c", "ans'
    assert [c["id"] for c in local_llm.parse_json(cut)["checks"]] == ["a", "b"]
    assert local_llm.parse_json('Sure! {"a": 1} done') == {"a": 1}
    with pytest.raises(ValueError):
        local_llm.parse_json("nothing")


def test_convert_is_routed_to_the_local_model(monkeypatch, tmp_path):
    seen = {}

    def fake_convert(s, desc, lang, transcript, gender=None, timer=None):
        seen["call_is_local"] = describe_clip.call is local_llm.call
        return {"claims": []}, [], 0.0
    monkeypatch.setattr(describe_clip, "convert", fake_convert)
    claims, problems = llm.convert_once({"description": "A calm voice.", "language": "hindi", "text": "t",
                                         "item_id": "i1"}, llm.Budget(None), tmp_path / "raw.jsonl")
    assert seen["call_is_local"] and claims == {"claims": []}
    assert describe_clip.call is not local_llm.call              # patch undone afterwards


def test_family_detection():
    assert local_llm.family("Qwen/Qwen2.5-Omni-7B") == "omni"
    assert local_llm.family("Qwen/Qwen2-Audio-7B-Instruct") == "audio"
    with pytest.raises(ValueError):
        local_llm.family("meta-llama/Llama-3.1-8B")
