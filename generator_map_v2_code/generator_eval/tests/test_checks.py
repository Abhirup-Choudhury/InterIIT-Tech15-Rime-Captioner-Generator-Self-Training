import csv
import json

import numpy as np
import pytest

from core import data, settings
from core.measure import measure_clip
from relevance import checks
from relevance.claims import flatten
from scripts import gt_selfcheck
from tests.conftest import ROWS
from vendors import describe_clip

SR = 16000


def atomic(atomic_id, **kw):
    return {"atomic_id": atomic_id, "item_type": describe_clip.ATOMIC_TO_TYPE[atomic_id],
            "check_id": f"000.{atomic_id}", "label": "", **kw}


def tone(seconds, f0=185.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return sum(0.3 / k * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 6)).astype(np.float32)


def test_every_registry_id_routed():
    assert set(checks.ROUTE) == set(describe_clip.ATOMIC_TO_TYPE)
    assert set(checks.ROUTE.values()) <= {"dsp", "judge", "asr"}
    assert {a for a, r in checks.ROUTE.items() if r == "dsp"} == set(checks.CHECKERS)


def test_median_f0_185_tone():
    m = measure_clip(tone(2.0), 24000, "")
    assert checks.check(atomic("median_f0", value="185", unit="Hz"), m).met is True
    assert checks.check(atomic("median_f0", value="110", unit="Hz"), m).met is False


def test_pause_duration_timed():
    y = np.concatenate([tone(1.0), np.zeros(int(0.6 * SR), np.float32), tone(1.4)])
    m = measure_clip(y, 24000, "")
    claim = lambda s, e: checks.check(atomic("pause_duration", value="600", unit="ms", start=s, end=e), m).met
    assert claim(1.0, 1.6) is True
    assert claim(1.2, 1.8) is True
    assert claim(3.0, 3.6) is False


def test_pitch_fall_hz_read_as_semitones():
    m = {"segments": [{"start_s": 0.0, "end_s": 2.0, "final_pitch_move_semitones": -4.2}]}
    r = checks.check(atomic("pitch_fall", value="4", unit="Hz", start=0.0, end=2.0), m)
    assert r.met is True and "semitones" in r.note
    m["segments"][0]["final_pitch_move_semitones"] = 4.0
    assert checks.check(atomic("pitch_fall", value="4", unit="Hz", start=0.0, end=2.0), m).met is False


def test_loudness_quieter_vs_loudest():
    m = {"segments": [{"start_s": 0.0, "end_s": 2.0, "level_db_vs_loudest": -3.0},
                      {"start_s": 2.5, "end_s": 4.0, "level_db_vs_loudest": -9.5},
                      {"start_s": 4.5, "end_s": 6.0, "level_db_vs_loudest": -6.0}]}
    claim = lambda s, e, label="quieter": checks.check(atomic("loudness_level", label=label, start=s, end=e), m)
    r = claim(2.5, 4.0)
    assert r.met is True and r.measured == -9.5
    assert claim(4.5, 6.0).met is False                      # only 3 dB below the others' median, not below -7
    assert claim(0.0, 2.0, "louder").met is True
    assert claim(2.5, 4.0, "relaxed").met is None


def test_loudness_quieter_single_segment_decided():
    m = {"segments": [{"start_s": 0.0, "end_s": 3.0, "level_db_vs_loudest": -4.0}]}
    assert checks.check(atomic("loudness_level", label="quieter", start=0.0, end=3.0), m).met is False


def test_eleventh_segment_is_none():
    segs = [{"start_s": i, "end_s": i + 0.8, "median_pitch_hz": 200} for i in range(10)]
    m = {"segments": segs, "speech_segments_s": [[g["start_s"], g["end_s"]] for g in segs], "pauses_s": []}
    r = checks.check(atomic("pitch_level", value="200", unit="Hz", start=10.5, end=11.0), m)
    assert r.met is None and "beyond 10" in r.note
    assert checks.check(atomic("pitch_level", value="200", unit="Hz", start=3.0, end=3.5), m).met is True


def test_row3_pitch_contour_fails_run_a():
    row = ROWS[2]
    [a] = [a for a in flatten(json.loads(row["claims_json"])) if a["atomic_id"] == "pitch_contour"]
    assert a["label"] == "falls gently"
    assert checks.check(a, json.loads(row["measure_json"])).met is False


def test_judge_and_asr_ids_are_none():
    assert checks.check(atomic("voice_quality", label="breathy"), {}).met is None
    r = checks.check(atomic("language", label="hindi"), {})
    assert r.met is None and r.route == "asr"


def test_unknown_label_is_none():
    r = checks.check(atomic("loudness_stability", label="relaxed"), {"loudness_change_db": 0.5})
    assert r.met is None and "label" in r.note


def test_missing_room_is_none():
    assert checks.check(atomic("room_size", label="small room"), {"background": "x"}).met is None


def test_negative_claims():
    m = {"pauses_s": [], "clipped": False, "room": "dry: the voice stops cleanly, no audible room tail"}
    assert checks.check(atomic("pause_presence", label="no pauses of 200 ms or more"), m).met is True
    assert checks.check(atomic("clipping", label="no clipping"), m).met is True
    assert checks.check(atomic("reverberation_presence", label="no reverberation"), m).met is True


def test_measure_clip_cached(monkeypatch):
    y = tone(1.0)
    first = measure_clip(y, 24000, "")
    monkeypatch.setattr(describe_clip, "analyse", lambda *a: pytest.fail("cache miss"))
    assert measure_clip(y, 24000, "") == first


def test_gt_selfcheck_fixture_db(db, monkeypatch, tmp_cache):
    monkeypatch.setattr(settings, "DB_PATH", str(db))
    gt_selfcheck.main(["--language", "hindi", "--n", "20", "--skip-b"])
    out = tmp_cache / "selfcheck"
    claims_csv = list(csv.DictReader(open(out / "selfcheck_claims.csv")))
    clips_csv = list(csv.DictReader(open(out / "selfcheck_clips.csv")))
    atomic_csv = list(csv.DictReader(open(out / "selfcheck_atomic.csv")))
    assert len(clips_csv) == sum(r["language"] == "hindi" for r in ROWS)
    contour = [r for r in claims_csv if r["clip_id"] == ROWS[2]["clip_id"] and r["atomic_id"] == "pitch_contour"]
    assert [r["met_a"] for r in contour] == ["False"]
    assert {"median_f0", "pause_duration"} <= {r["atomic_id"] for r in atomic_csv}


def test_cutoff_value_unit_by_magnitude():
    m = {"channel": "narrowband, telephone-like: speech band cut off sharply near 4.2 kHz"}
    for value in ("4.2", "4200"):
        assert checks.check(atomic("phone_channel", label="narrowband telephone", value=value, unit="Hz"), m).met
        assert checks.check(atomic("bandwidth_cutoff", label="sharp cutoff", value=value, unit="Hz"), m).met
