"""Unit tests for the pure reward functions (no examiner, no GPU)."""
import math

import pytest

from rime_grpo.rewards.combine import STAGES, combine
from rime_grpo.rewards.ectr import ectr_reward, expand_point, parse_interval, tiou
from rime_grpo.rewards.esr import esr_reward, normalise_letter
from rime_grpo.rewards.length import count_words, length_reward, truncate_words

QS = [{"qid": f"q{i}", "answer": a} for i, a in enumerate("ABCD", 1)]


def test_esr_all_correct():
    r = esr_reward(QS, {"q1": "A", "q2": "B", "q3": "C", "q4": "D"})
    assert r.reward == 1.0 and r.correct == 4


def test_esr_asymmetric_scoring():
    # one correct (+1), one abstain (-0.5), one wrong (-1), one missing (-0.5, counted as invalid)
    r = esr_reward(QS, {"q1": "A", "q2": "E", "q3": "A"})
    assert r.reward == pytest.approx((1 - 0.5 - 1 - 0.5) / 4)
    assert (r.correct, r.abstained, r.wrong, r.invalid) == (1, 1, 1, 1)


def test_esr_all_abstain_beats_all_wrong():
    abstain = esr_reward(QS, {q["qid"]: "E" for q in QS}).reward
    wrong = esr_reward(QS, {"q1": "B", "q2": "C", "q3": "D", "q4": "A"}).reward
    assert abstain == -0.5 and wrong == -1.0


def test_esr_letter_normalisation():
    assert normalise_letter(" b) ") == "B"
    assert normalise_letter("Option D") == "D"
    assert normalise_letter("(e)") == "E"
    assert normalise_letter("maybe") is None and normalise_letter(None) is None


def test_esr_empty_and_bad_weights():
    assert esr_reward([], {}).reward == 0.0
    with pytest.raises(ValueError):
        esr_reward(QS, {}, r_pos=1, r_abs=-1, r_neg=-0.5)


def test_tiou_basic():
    assert tiou((0, 2), (0, 2)) == 1.0
    assert tiou((0, 2), (1, 3)) == pytest.approx(1 / 3)
    assert tiou((0, 1), (2, 3)) == 0.0


def test_parse_interval_forms():
    assert parse_interval({"start": 1.0, "end": 2.5}, 0.25) == (1.0, 2.5)
    assert parse_interval([1, 2], 0.25) == (1.0, 2.0)
    assert parse_interval(3.0, 0.25) == (2.75, 3.25)                      # point -> [t-w, t+w]
    assert parse_interval({"start": 0.1, "end": 0.1}, 0.25) == (0.0, 0.35)  # clipped at 0
    assert parse_interval(None, 0.25) is None
    assert parse_interval({"start": 5, "end": 3}, 0.25) is None           # reversed
    assert parse_interval({"start": -1, "end": 3}, 0.25) is None
    assert parse_interval([float("nan"), 2], 0.25) is None
    assert parse_interval("soon", 0.25) is None
    assert parse_interval({"start": 50, "end": 52}, 0.25, duration=20) is None   # starts after the clip ends
    assert parse_interval({"start": 18, "end": 25}, 0.25, duration=20) == (18.0, 20.0)


def test_expand_point_clips_to_duration():
    assert expand_point(9.9, 0.25, duration=10.0) == (9.65, 10.0)


def test_ectr_reward():
    anchors = [{"aid": "a1", "start": 4.0, "end": 6.0, "kind": "interval"},
               {"aid": "a2", "start": 10.0, "end": 10.0, "kind": "point"},
               {"aid": "a3", "start": 1.0, "end": 2.0, "kind": "interval"}]
    preds = {"a1": {"start": 4.0, "end": 6.0},      # exact -> 1
             "a2": {"start": 10.0, "end": 10.0},    # point vs point -> 1
             "a3": None}                             # missing -> 0
    r = ectr_reward(anchors, preds, 0.25, duration=20.0)
    assert r.reward == pytest.approx(2 / 3) and r.found == 2
    # caption rounded to 0.1 s keeps most of the credit
    r2 = ectr_reward(anchors[:1], {"a1": {"start": 4.1, "end": 5.9}}, 0.25)
    assert r2.reward == pytest.approx(1.8 / 2.0)


def test_ectr_wrong_event_time_scores_zero():
    anchors = [{"aid": "a1", "start": 4.0, "end": 6.0, "kind": "interval"}]
    assert ectr_reward(anchors, {"a1": {"start": 12.0, "end": 14.0}}).reward == 0.0


def test_length_reward_piecewise():
    words = lambda n: " ".join(["w"] * n)  # noqa: E731
    assert length_reward(words(100)) == 1.0
    assert length_reward(words(280)) == 1.0
    assert length_reward(words(320)) == pytest.approx(0.5)
    assert length_reward(words(360)) == 0.0
    assert length_reward(words(900)) == 0.0
    assert length_reward("") == 1.0
    with pytest.raises(ValueError):
        length_reward("a", tau1=300, tau2=300)


def test_truncate_words():
    assert truncate_words("a b  c\nd e", 3) == "a b  c"
    assert truncate_words("a b", 5) == "a b"
    assert count_words(truncate_words(" ".join(["w"] * 500), 300)) == 300


def test_combine_stages():
    assert combine(1.0, 0.5, 1.0, STAGES["esr_len"]) == pytest.approx(1.2)
    assert combine(1.0, 0.5, 1.0, STAGES["full"]) == pytest.approx(1.7)
    assert not math.isnan(combine(-1.0, 0.0, 0.0))
