"""False-`other` routing, verifiers, calibration gate and penalty size (prompt 7.3)."""
import numpy as np

from configs import rubric_config as RC
from scoring import router as RT
from scoring import rubric as RB
from scoring.judge import LexicalJudge
from tests._harness import claim, clip, fact, run

CAL_OK = {"transcript": {"n": 50, "false_alarm": 0.0}, "dsp": {"n": 50, "false_alarm": 0.02},
          "event_tag": {"n": 50, "false_alarm": 0.0}}
SR = 16000


def _ctx(facts, **kw):
    for f in facts:
        f["cw"] = 1.0
    d = {"facts": facts}
    d.update(kw)
    return d


def test_router_classes():
    nothing = fact("event", ["any"], polarity="absent")
    ctx = _ctx([nothing, fact("gender", ["female"])])
    assert RT.route(claim("event", value="other", note="a door slams"), ctx)[0] == "contradicted"
    assert RT.route(claim("unmapped", value="other", note="speaker: a man speaking"), ctx)[0] == "contradicted"
    assert RT.route(claim("unmapped", value="other", note="speaker says the word 'gaadi'"), _ctx([]))[1] == "transcript"
    assert RT.route(claim("background", value="other", note="mains hum at 50 Hz"), _ctx([]))[1] == "dsp"
    assert RT.route(claim("background", value="other", note="a dog barks"), _ctx([]))[1] == "event_tag"
    assert RT.route(claim("subtext" and "unmapped", value="other", note="subtext: warm and pleasant"), _ctx([]))[0] == "uncheckable"


def test_transcript_verifier():
    tr = "आज मौसम बहुत अच्छा है हम शाम को बाज़ार चलेंगे"
    assert RT.verify_transcript(["mausam"], tr) == 0.0
    assert RT.verify_transcript(["bazaar"], tr) == 0.0
    assert RT.verify_transcript(["kitaab"], tr) == 1.0
    assert RT.verify_transcript(["ji"], tr) is None          # too short to check
    assert RT.verify_transcript(["kitaab"], None) is None


def test_dsp_verifier_hum():
    t = np.arange(SR * 2) / SR
    voice = 0.2 * np.sin(2 * np.pi * 220 * t)
    hum = voice + 0.05 * np.sin(2 * np.pi * 50 * t)
    c = claim("background", value="other", note="mains hum")
    assert RT.verify_dsp("hum", c, (hum, SR)) == 0.0
    assert RT.verify_dsp("hum", c, (voice + 1e-4 * np.random.default_rng(0).standard_normal(len(t)), SR)) == 1.0


def test_calibration_gate():
    assert RT.check_usable("transcript", {})[0] is False                       # uncalibrated
    assert RT.check_usable("dsp", {"dsp": {"n": 10, "false_alarm": 0.2}})[0] is False
    assert RT.check_usable("dsp", CAL_OK)[0] is True


def test_penalty_size_and_vague_free():
    J = LexicalJudge()
    g = fact("gender", ["female"])
    c = clip([g])
    ctx = {"transcript": "आज मौसम बहुत अच्छा है"}
    bad = claim("unmapped", value="other", note="speaker says the word 'kitaab'")
    r = RB.score_clip(c, [claim("gender", value="female"), bad], J, ctx=ctx, calibration=CAL_OK)
    pen = [p for p in r["penalties"] if p["reason"] == "false_other"]
    u = RC.TYPE_WEIGHTS["speaker"] / 1
    assert len(pen) == 1 and abs(pen[0]["amount"] - (-0.5 * u * 1.0)) < 1e-9
    # uncalibrated -> inconclusive, no penalty
    r = RB.score_clip(c, [claim("gender", value="female"), bad], J, ctx=ctx, calibration={})
    assert not [p for p in r["penalties"] if p["reason"] == "false_other"]
    assert r["false_other"]["inconclusive"] == 1
    # vague / subjective -> never penalised, counted unverified
    vague = claim("unmapped", value="other", note="subtext: warm reflective pleasant tone")
    r = RB.score_clip(c, [vague], J, ctx=ctx, calibration=CAL_OK)
    assert not r["penalties"] and r["false_other"]["unverified"] == 1


def test_event_tag_without_backend_is_inconclusive():
    res = RT.assess(claim("background", value="other", note="a dog barks"), _ctx([]), CAL_OK)
    assert res["status"] == "inconclusive" and res["p_false"] is None


def test_supported_other_not_routed():
    J = LexicalJudge()
    f = fact("background", ["other"], note="faint periodic fan whoosh under the voice")
    c = clip([f])
    r = RB.score_clip(c, [claim("background", value="other", note="faint periodic fan whoosh under the voice")], J,
                      calibration=CAL_OK)
    assert r["false_other"]["supported"] == 1 and not r["false_other_log"]


if __name__ == "__main__":
    run(globals())
