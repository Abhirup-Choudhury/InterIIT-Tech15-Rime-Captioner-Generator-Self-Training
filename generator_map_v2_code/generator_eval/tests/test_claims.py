import copy
import json

import pytest

from core import llm
from relevance import claims
from vendors import describe_clip
from tests.conftest import ROWS

ROW1 = json.loads(ROWS[0]["claims_json"])


def test_flatten_row1_one_per_atomic():
    flat = claims.flatten(ROW1)
    stored = [a for g in ROW1["claims"] for a in g["atomics"]]
    assert len(flat) == len(stored)
    assert [a["atomic_id"] for a in flat] == [a["atomic_id"] for a in stored]
    assert flat[0]["item_type"] == "speaker" and flat[0]["check_id"] == "000.language"
    assert len({a["check_id"] for a in flat}) == len(flat)


def test_flatten_merges_exact_duplicates():
    cj = copy.deepcopy(ROW1)
    pitch = next(g for g in cj["claims"] if g["item_type"] == "pitch")
    pitch["atomics"].append(dict(pitch["atomics"][0]))
    assert len(claims.flatten(cj)) == len(claims.flatten(ROW1))


def test_flatten_keeps_near_duplicates():
    cj = copy.deepcopy(ROW1)
    timing = next(g for g in cj["claims"] if g["item_type"] == "timing")
    pause = next(a for a in timing["atomics"] if a["atomic_id"] == "pause_duration")
    timing["atomics"].append({**pause, "end": pause["end"] + 0.1})
    assert len(claims.flatten(cj)) == len(claims.flatten(ROW1)) + 1


def test_convert_pv_matches_rows():
    assert claims.convert_pv() == ROWS[0]["convert_pv"] == "91fefd3a440d"


@pytest.fixture
def converter(monkeypatch):
    """describe_clip.convert replaced by a counter returning row 1's claims (a recorded convert result)."""
    calls = []

    def convert(s, desc, lang, transcript, gender=None):
        calls.append({"desc": desc, "lang": lang, "transcript": transcript, "gender": gender})
        return ROW1, [], 0.001
    monkeypatch.setattr(llm, "session", lambda: type("S", (), {"log": []})())
    monkeypatch.setattr(describe_clip, "convert", convert)
    return calls


def test_claims_for_uses_claims_json_no_store_lookup(converter, tmp_path):
    item = {"clip_id": "x", "claims_json": ROW1, "convert_pv": claims.convert_pv(), "description": "d"}
    assert claims.claims_for(item, None, llm.Budget(0.0), tmp_path / "raw.jsonl") is ROW1   # no store, no budget
    assert converter == []


def test_second_claims_for_free_text_converts_zero_times(converter, tmp_path):
    store, budget = claims.open_store(), llm.Budget(1.0)
    item = {"item_id": "x", "language": "hindi", "text": "नमस्ते", "description": "A woman speaks " + "w " * 400}
    assert claims.claims_for(item, store, budget, tmp_path / "raw.jsonl") == ROW1
    assert claims.claims_for(dict(item), store, budget, tmp_path / "raw.jsonl") == ROW1
    assert len(converter) == 1 and budget.usage["calls"] == 1
    assert len(converter[0]["desc"].split()) == 300 and converter[0]["transcript"] == "नमस्ते"


def test_failed_conversion_not_stored(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "session", lambda: type("S", (), {"log": []})())
    empty = {"clip_id": None, "description": "d", "transcript": "", "claims": [], "unmapped_claims": []}
    monkeypatch.setattr(describe_clip, "convert", lambda *a, **k: (empty, ["conversion failed: convert: timeout"], 0.0))
    store, budget = claims.open_store(), llm.Budget(1.0)
    item = {"item_id": "x", "language": "tamil", "text": "t", "description": "a new description"}
    assert claims.claims_for(item, store, budget, tmp_path / "raw.jsonl") == empty
    assert claims.store_get(store, "a new description") is None and budget.usage["failures"] == 1


def test_claims_for_returns_stored(converter, tmp_path):
    store = claims.open_store()
    claims.store_put(store, "a new description", ROW1, ["p"])
    item = {"item_id": "x", "claims_json": None, "description": "a new description"}
    assert claims.claims_for(item, store, llm.Budget(1.0), tmp_path / "raw.jsonl") == ROW1
    assert claims.store_get(store, "another description") is None and converter == []
