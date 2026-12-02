import numpy as np

from core.measure import measure_clip
from core.schema import CheckResult
from relevance import fixed

SR = 16000
RNG = np.random.default_rng(0)


def tone(s, amp=0.3):
    t = np.arange(int(s * SR)) / SR
    return sum(amp / k * np.sin(2 * np.pi * k * 180 * t) for k in range(1, 5)).astype(np.float32)


def quiet(s):
    return (1e-4 * RNG.standard_normal(int(s * SR))).astype(np.float32)        # far below speech, not exact zeros


def atomic(atomic_id, item_type="channel", **kw):
    return {"atomic_id": atomic_id, "item_type": item_type, "check_id": f"0.{atomic_id}", "label": "", **kw}


def by_name(results):
    return {r.atomic_id: r for r in results}


ALL_YES = {"no_artefacts": False, "one_voice": True, "natural_timing": True, "events_real": True}


def test_clipping_flag_and_requested_clipping():
    y = np.clip(tone(2.0, amp=1.5), -1, 1)
    m = measure_clip(y, 24000, "")
    assert m["clipped"] is True
    assert fixed.flag_clipping([], m) is True
    assert fixed.flag_clipping([atomic("clipping", label="clipped syllables")], m) is False
    assert fixed.flag_clipping([atomic("clipping", label="no clipping")], m) is True
    r = by_name(fixed.fixed_checks([], m, y, "क ख", "क ख", ALL_YES))["no_artefacts"]
    assert r.met is False and "clipping" in r.note


def test_long_pause_flag_and_requested_pause():
    y = np.concatenate([tone(1.0), quiet(2.5), tone(1.0)])
    m = measure_clip(y, 24000, "")
    assert any(e - s > 2.0 for s, e in m["pauses_s"])
    assert fixed.flag_long_pause([], m) is True
    asked = [atomic("pause_duration", "timing", value="2500", unit="ms", start=1.0, end=3.5)]
    assert fixed.flag_long_pause(asked, m) is False
    assert fixed.flag_long_pause([atomic("pause_duration", "timing", value="600", unit="ms")], m) is True
    r = by_name(fixed.fixed_checks([], m, y, "क ख", "क ख", ALL_YES))["natural_timing"]
    assert r.met is False and "long_pause" in r.note
    assert by_name(fixed.fixed_checks(asked, m, y, "क ख", "क ख", ALL_YES))["natural_timing"].met is True


def test_zero_run_flag_and_digital_silence_asked():
    y = np.concatenate([tone(1.0), np.zeros(int(0.4 * SR), np.float32), tone(1.0)])
    m = measure_clip(y, 24000, "")
    assert fixed.flag_zero_run([], m, y) is True
    assert fixed.flag_zero_run([], m, np.concatenate([tone(1.0), quiet(0.4), tone(1.0)])) is False
    assert fixed.flag_zero_run([atomic("noise_floor", label="digital silence")], m, y) is False
    assert fixed.flag_zero_run([], {"speech_segments_s": []}, y) is None


def test_truncation_flag():
    assert fixed.flag_truncation([], "मैं कल घर जाऊंगा", "मैं कल") is True
    assert fixed.flag_truncation([], "मैं कल घर जाऊंगा।", "मैं कल घर जाऊंगा") is False
    assert fixed.flag_truncation([], "मैं कल घर जाऊंगा", None) is None
    assert fixed.flag_truncation([atomic("cut_off", "timing", label="cut off at end")], "क ख ग", "क") is False


def test_one_voice_skipped_for_two_speakers():
    m = {"clipped": False, "speech_segments_s": [[0, 1]], "pauses_s": []}
    y = tone(1.0)
    names = lambda atoms: set(by_name(fixed.fixed_checks(atoms, m, y, "क", "क", ALL_YES)))
    assert "one_voice" in names([])
    assert "one_voice" not in names([atomic("speaker_count", "speaker", label="two speakers", value="2")])


def test_events_real_needs_event_claim():
    m = {"clipped": False, "speech_segments_s": [[0, 1]], "pauses_s": []}
    y = tone(1.0)
    names = lambda atoms: set(by_name(fixed.fixed_checks(atoms, m, y, "क", "क", ALL_YES)))
    assert "events_real" not in names([atomic("no_other_events", "other_sounds", label="nothing else")])
    assert "events_real" in names([atomic("event_presence", "event", label="laugh", start=1.0, end=1.5)])


def test_unjudged_sample_gives_none_unless_flagged():
    m = {"clipped": False, "speech_segments_s": [[0, 1]], "pauses_s": []}
    y = tone(1.0)
    res = by_name(fixed.fixed_checks([], m, y, "क", "क", None))
    assert all(r.met is None for r in res.values()) and set(res) == {"no_artefacts", "one_voice", "natural_timing"}
    res = by_name(fixed.fixed_checks([], dict(m, clipped=True), y, "क", "क", None))
    assert res["no_artefacts"].met is False and res["no_artefacts"].route == "fixed"


def test_judge_answers_and_cannot_tell():
    m = {"clipped": False, "speech_segments_s": [[0, 1]], "pauses_s": []}
    y = tone(1.0)
    results = [CheckResult(check_id="fixed.no_artefacts", atomic_id="no_artefacts", item_type="fixed", route="judge", met=True),
               CheckResult(check_id="fixed.one_voice", atomic_id="one_voice", item_type="fixed", route="judge", met=None),
               CheckResult(check_id="fixed.natural_timing", atomic_id="natural_timing", item_type="fixed", route="judge", met=True),
               CheckResult(check_id="004.voice_quality", atomic_id="voice_quality", item_type="source", route="judge", met=True)]
    answers = fixed.judge_answers(results)
    assert answers == {"no_artefacts": True, "one_voice": None, "natural_timing": True}
    res = by_name(fixed.fixed_checks([], m, y, "क", "क", answers))
    assert res["no_artefacts"].met is False                   # the judge heard artefacts
    assert res["one_voice"].met is None                        # cannot_tell stays undecided
    assert res["natural_timing"].met is True
