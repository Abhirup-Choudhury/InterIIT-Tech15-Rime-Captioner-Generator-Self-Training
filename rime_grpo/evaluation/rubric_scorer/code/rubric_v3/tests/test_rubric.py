"""Formula 7.5, families, `other` (7.2), absence rules, penalties, floors."""
from configs import rubric_config as RC
from scoring import rubric as RB
from scoring.judge import LexicalJudge
from tests._harness import claim, clip, fact, run

J = LexicalJudge()


def _score(facts, claims, **kw):
    return RB.score_clip(clip(facts), claims, J, **kw)


def test_worked_example_subtext():
    """Prompt 7.5: subtext w=2, families purpose, affect, subtext:other (2 facts) -> 0.90."""
    facts = [fact("purpose", ["corpus_reading"]), fact("affect", ["neutral"]),
             fact("unmapped", ["other"], note="subtext: the laugh is self mocking"),
             fact("unmapped", ["other"], note="subtext: quiet resignation toward listener")]
    claims = [claim("purpose", value="corpus_reading"), claim("affect", value="neutral"),
              claim("unmapped", value="other", note="subtext: the laugh is self mocking")]
    r = _score(facts, claims)
    assert abs(r["numerator"] - 1.5) < 1e-9, r["numerator"]
    assert abs(r["denominator"] - 2.5 * 2 / 3) < 1e-9
    assert abs(r["per_type"]["subtext"] - 0.9) < 1e-9
    assert abs(r["score"] - 0.9) < 1e-9


def test_family_weight_shared_and_absent_types_excluded():
    facts = [fact("gender", ["female"]), fact("language", ["hi"]), fact("median_f0", numbers=[200.0])]
    r = _score(facts, [claim("gender", value="female")])
    # speaker: 2 families u=1 each; pitch: 1 family u=2. numerator=1, denominator=4
    assert abs(r["score"] - 0.25) < 1e-9
    assert set(r["per_type"]) == {"speaker", "pitch"}


def test_c_multiplier_and_drop():
    f1 = fact("median_f0", numbers=[200.0], c=0.5)
    f2 = fact("gender", ["male"], c=0.0)
    r = _score([f1, f2], [claim("median_f0", number=200.0)])
    assert [f["family"] for f in r["families"]] == ["median_f0"]     # c=0 dropped from denominator
    assert abs(r["families"][0]["u"] - 1.0) < 1e-9                   # u_t * mean(c) = 2 * 0.5
    assert abs(r["score"] - 1.0) < 1e-9


def test_clip_floor_keeps_raw():
    r = _score([fact("gender", ["male"])], [claim("gender", value="female")])
    assert r["score"] == 0.0 and r["raw"] < 0


def test_other_cap_and_perfect_ten():
    f = fact("background", ["other"], note="faint periodic fan whoosh under the voice")
    r = _score([f], [claim("background", value="other", note="faint periodic fan whoosh under the voice")])
    assert r["families"][0]["hmax"] == 0.5 and abs(r["score"] - 1.0) < 1e-9
    r = _score([f], [])
    assert r["score"] == 0.0


def test_other_never_negative():
    f = fact("background", ["other"], note="faint periodic fan whoosh under the voice")
    r = _score([f], [claim("background", value="other", note="loud traffic and sirens")])
    assert r["facts"][f["fact_id"]]["credit"] >= 0


def test_other_unplaced_halves():
    f = fact("event", ["other"], start=3.4, end=3.5, note="dry alveolar click transient")
    r = _score([f], [claim("event", value="other", note="dry alveolar click transient")])
    assert abs(r["facts"][f["fact_id"]]["s"] - 0.5) < 1e-9


def test_strict_other_requires_full_match():
    f = fact("background", ["other"], note="faint periodic fan whoosh under the voice")
    r = _score([f], [claim("background", value="other", note="fan whoosh")], strict=True)
    assert r["facts"][f["fact_id"]]["credit"] == 0.0


def test_item_absence_rules():
    nothing = fact("event", ["any"], polarity="absent")
    assert nothing["family"] == "event=any_absent" and nothing["type"] == "other_sounds"
    same = [claim("event", value="any", polarity="absent")]
    assert _score([nothing], same)["score"] == 1.0                                  # +1
    assert _score([nothing], [])["score"] == 0.0                                    # silence 0
    r = _score([nothing], same + [claim("background", value="music")])
    assert r["raw"] < 0                                                             # contrary -1
    # a contrary-looking claim that matches a TRUE fact does not count against the absence
    bg = fact("background", ["hum"])
    r = _score([nothing, bg], same + [claim("background", value="hum")])
    assert abs(r["score"] - 1.0) < 1e-9


def test_feature_absence_only_when_spoken_about():
    nocreak = fact("voice_quality", ["creaky"], polarity="absent")
    modal = fact("voice_quality", ["modal"])
    r = _score([nocreak, modal], [claim("voice_quality", value="modal")])
    assert r["families"][0]["n"] == 1            # left out: candidate silent about creak
    r = _score([nocreak, modal], [claim("voice_quality", value="modal"), claim("voice_quality", value="creaky")])
    assert r["families"][0]["n"] == 2 and r["score"] < 1.0


def test_split_atoms_make_own_families():
    a = fact("articulation", ["lengthened"])
    b = fact("articulation", ["cut_off"])
    assert (a["type"], a["family"]) == ("morphology", "articulation=lengthened")
    assert (b["type"], b["family"]) == ("timing", "articulation=cut_off")
    pe = fact("phrase_ending", ["fall"], [-2.0])
    assert pe["type"] == "morphology"


def test_planted_penalty():
    f = fact("gender", ["male"])
    planted = [{"clip_id": "t", "atom": "background", "value": "music", "start": None, "end": None,
                "type": "other_sounds"}]
    r = _score([f], [claim("gender", value="male"), claim("background", value="music")], planted=planted)
    assert any(p["reason"] == "planted" for p in r["penalties"])
    assert r["raw"] < 1.0


def test_existing_penalties():
    f = fact("pause", numbers=[350.0], start=2.7, end=3.05)
    ctx = {"speech_segments": [[0.0, 2.7], [3.05, 9.0]], "silent_regions": [(2.7, 3.05)]}
    cl = [claim("pause", number=300.0, start=5.0, end=5.3), claim("event", value="laugh", start=2.75, end=3.0),
          claim("gender", value="male"), claim("gender", value="female")]
    r = _score([f], cl, ctx=ctx)
    reasons = sorted(p["reason"] for p in r["penalties"])
    assert reasons == ["pause_in_speech", "second_speaker", "sound_in_silence"], reasons


def test_type_floor():
    f = fact("gender", ["male"])
    planted = [{"clip_id": "t", "atom": "event", "value": v, "start": None, "end": None, "type": "event"}
               for v in ("laugh", "tone", "throat_or_cough")]
    r = _score([f], [claim("event", value="laugh"), claim("event", value="tone"),
                     claim("event", value="throat_or_cough")], planted=planted)
    # 3 planted x 3 = -9 on type event, floored at -1 x 3
    assert abs(r["numerator"] - (-3.0)) < 1e-9


def test_golden_is_ceiling():
    facts = [fact("gender", ["female"]), fact("median_f0", numbers=[210.0]),
             fact("event", ["breath"], start=2.8, end=3.0), fact("event", ["any"], polarity="absent"),
             fact("background", ["other"], note="faint periodic fan whoosh"),
             fact("breath_group", start=0.0, end=2.7), fact("breath_group", start=3.0, end=5.8),
             fact("breath_group", count=2)]
    c = clip(facts)
    r = RB.score_clip(c, RB.golden_claims(c), J)
    assert abs(r["score"] - 1.0) < 1e-9, r["facts"]


def test_unmapped_without_type_ignored():
    r = _score([fact("gender", ["male"])], [claim("unmapped", value="other", note="something odd")])
    assert r["diag"]["ignored_unmapped"] == 1


if __name__ == "__main__":
    run(globals())
