import json
from pathlib import Path

import numpy as np
import pytest

from core import llm
from relevance import judge
from relevance.checks import check
from relevance.claims import flatten
from tests.conftest import ROWS
from vendors import describe_clip

REPLY = json.loads((Path(__file__).parent / "fixtures" / "judge_reply_row1.json").read_text())
M1 = json.loads(ROWS[0]["measure_json"])
JUDGED = [a for a in flatten(json.loads(ROWS[0]["claims_json"])) if check(a, M1).route == "judge"]
Y = np.zeros(16000, np.float32)


@pytest.fixture
def calls(monkeypatch):
    sent = []

    def call(s, system, user, audio_b64=None, json_out=True, kind="call"):
        sent.append({"system": system, "user": user, "audio": audio_b64, "kind": kind})
        return REPLY, 0.002
    monkeypatch.setattr(llm, "session", lambda: type("S", (), {"log": []})())
    monkeypatch.setattr(describe_clip, "call", call)
    return sent


def run(text="नमस्ते", checks=JUDGED, y=Y, repeat=0, tmp=None):
    return judge.judge_sample(y, text, checks, llm.LocalCache(), llm.Budget(1.0), tmp / "raw.jsonl", repeat=repeat)[0]


def test_static_prompt_byte_identical(calls, tmp_path):
    run("पहला", tmp=tmp_path)
    run("दूसरा", JUDGED[:2], np.ones(8000, np.float32) * 0.1, tmp=tmp_path)
    assert len(calls) == 2 and calls[0]["system"] == calls[1]["system"] == judge.prompt()
    assert calls[0]["system"].encode() == judge.settings.JUDGE_PROMPT.read_bytes()
    assert calls[0]["kind"] == "judge" and calls[0]["audio"] == describe_clip.wav_b64(Y)


def test_recorded_reply_maps_to_check_results(calls, tmp_path):
    res = {r.check_id: r for r in run(tmp=tmp_path)}
    assert res["001.speaker_gender"].met is True and res["001.speaker_gender"].route == "judge"
    assert res["003.speaker_age_range"].met is None                       # cannot_tell
    assert res["004.voice_quality"].met is False and "bright" in res["004.voice_quality"].note
    assert res["034.no_other_events"].met is True                         # "Yes " normalised
    assert res["035.individual_addressee"].met is None and "unreadable" in res["035.individual_addressee"].note
    assert res["036.speech_purpose"].met is None and res["036.speech_purpose"].note == "judge gave no answer"
    assert res["fixed.no_artefacts"].met is False and res["fixed.one_voice"].met is True
    assert res["fixed.events_real"].met is None
    assert len(res) == len(JUDGED) + 4


def test_user_message_has_no_measurements(calls, tmp_path):
    run(tmp=tmp_path)
    msg = json.loads(calls[0]["user"])
    assert msg["text"] == "नमस्ते"
    assert [c["id"] for c in msg["checks"]] == [a["check_id"] for a in JUDGED]
    assert all(set(c) <= {"id", "item_type", "atomic_id", "label", "value", "unit", "start", "end"} for c in msg["checks"])
    for key in M1:
        assert f'"{key}"' not in calls[0]["user"]


def test_cached_and_repeat(calls, tmp_path):
    cache, budget = llm.LocalCache(), llm.Budget(1.0)
    cached = [judge.judge_sample(Y, "t", JUDGED, cache, budget, tmp_path / "raw.jsonl", repeat=r)[1] for r in (0, 0, 1)]
    assert len(calls) == 2 and budget.usage["cache_hits"] == 1 and cached == [False, True, False]


def test_broken_sample_not_sent(calls):
    res = judge.broken_results(JUDGED)
    assert calls == [] and all(r.met is False and r.route == "none" for r in res) and len(res) == len(JUDGED)


def test_failed_call_gives_none(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "session", lambda: type("S", (), {"log": []})())
    monkeypatch.setattr(describe_clip, "call", lambda *a, kind="call", **k: (_ for _ in ()).throw(RuntimeError(f"{kind}: timeout")))
    res = run(tmp=tmp_path)
    assert all(r.met is None and r.note == "judge call failed" for r in res)


def test_pilot_fixture_db(db, calls, monkeypatch, capsys):
    from core import settings
    from scripts import pilot
    monkeypatch.setattr(settings, "DB_PATH", str(db))
    monkeypatch.setattr(pilot.data, "load_gt_audio", lambda item: (Y, 16000))
    pilot.main(["--language", "hindi", "--clips", "3"])
    out = capsys.readouterr().out
    assert len(calls) == 6 and "cache hits 0" in out and "agreement between passes" in out and "no_artefacts" in out


def test_parse_answers_reads_top_level_fixed_keys():
    """The local judge writes the four fixed answers as top-level keys; they must not be lost."""
    from relevance.judge import parse_answers
    reply = {"checks": [{"id": "001.x", "answer": "yes"}], "fixed.one_voice": "yes", "fixed.no_artefacts": "cannot_tell"}
    a = parse_answers(reply)
    assert a["fixed.one_voice"]["answer"] == "yes" and a["fixed.no_artefacts"]["answer"] == "cannot_tell"
    assert a["001.x"]["answer"] == "yes"
    assert parse_answers(None) == {}
    both = parse_answers({"checks": [{"id": "fixed.one_voice", "answer": "no"}], "fixed.one_voice": "yes"})
    assert both["fixed.one_voice"]["answer"] == "no"          # the list wins
