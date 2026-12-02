"""Truth building and automatic conflict resolution (prompt section 5)."""
from scoring import truth as T
from tests._harness import run


def test_rule1_majority_and_policies():
    r = T.resolve_scalar("median_f0", {"A": 150.0, "B": 152.0, "C": 190.0})
    assert r["rule_id"] == "R1_majority" and r["numbers"] == [151.0]
    assert r["c"] == {"strict": 0.0, "default": 1.0, "lenient": 1.0}
    assert sorted(r["lenient_numbers"]) == [150.0, 152.0, 190.0]
    r = T.resolve_scalar("median_f0", {"A": 150.0, "B": 152.0, "C": 151.0})
    assert r["rule_id"] == "R1_all_agree" and r["c"]["strict"] == 1.0


def test_rule2_set_valued_and_rule3_single():
    r = T.resolve_scalar("pitch_range", {"A": 9.0, "B": 13.0, "C": 16.0})
    assert r["rule_id"] == "R2_set_valued" and r["c"]["default"] == 0.5 and len(r["numbers"]) == 3
    r = T.resolve_scalar("pitch_range", {"A": 9.0})
    assert r["rule_id"] == "R3_single" and r["c"]["default"] == 1.0


def test_noise_by_class_with_boundary():
    # 45 and 52 dB both 'well_below_voice' even though 7 dB apart
    r = T.resolve_classes({"A": T.noise_classes(45.0), "B": T.noise_classes(52.0)})
    assert r["rule_id"] == "R6_class_agree" and r["values"] == ["well_below_voice"]
    # 20 / 30 / 50: 20 and 30 share clearly_audible -> majority
    r = T.resolve_classes({s: T.noise_classes(v) for s, v in {"A": 20.0, "B": 30.0, "C": 50.0}.items()})
    assert r["rule_id"] == "R6_class_majority" and r["values"] == ["clearly_audible"]


def _clip(**kw):
    base = {"clip_id": "x", "duration": 5.0, "language": "hi",
            "metadata": {"gender": "male", "age_range": [31, 36], "scenario": "extempore"},
            "measurements": {"A": {"median_f0": 120.0}}}
    base.update(kw)
    return base


def test_metadata_atoms_and_scenario():
    rc, ov = T.build_clip(_clip())
    by = {f["atom"]: f for f in rc["facts"]}
    assert by["speech_mode"]["values"] == ["spontaneous"]
    assert by["age_group"]["values"] == ["30-45"] and by["gender"]["origin"] == "metadata"


def test_metadata_dsp_conflict_drops_item():
    rc, ov = T.build_clip(_clip(measurements={"A": {"median_f0": 260.0}}))
    assert "gender" not in {f["atom"] for f in rc["facts"]}
    assert any(r["rule_id"] == "R5_meta_dsp_conflict" for r in ov)


def test_teacher_consistency_and_hedged_skip():
    C = lambda **k: dict({"evidence": "e"}, **k)
    clip = _clip(teacher={"description": "rough voice with a laugh", "runs": [
        [C(atom="voice_quality", value="rough"), C(atom="event", value="laugh", start=1.0, end=1.5),
         C(atom="timbre", value="dark", hedged=True)],
        [C(atom="voice_quality", value="rough")],
        [C(atom="voice_quality", value="rough"), C(atom="event", value="laugh", start=1.1, end=1.4)]]})
    rc, ov = T.build_clip(clip)
    by = {f["atom"]: f for f in rc["facts"] if f["origin"] == "teacher"}
    assert by["voice_quality"]["c"]["default"] == 1.0
    assert by["event"]["c"]["default"] == 1.0 and by["event"]["c"]["strict"] == 0.0   # 2 of 3
    assert "timbre" not in by and rc["log"]["skipped_hedged"] == 1


def test_single_run_unverified():
    clip = _clip(teacher={"description": "a rough voice", "runs": [[{"atom": "voice_quality", "value": "rough", "evidence": "rough"}]]})
    rc, _ = T.build_clip(clip)
    f = [f for f in rc["facts"] if f["atom"] == "voice_quality"][0]
    assert f["unverified"] and f["c"]["default"] == 1.0


def test_other_gate():
    clip = _clip(teacher={"description": "a faint periodic fan whoosh behind the voice", "runs": [[
        {"atom": "background", "value": "other", "note": "faint periodic fan whoosh", "evidence": "fan"},
        {"atom": "background", "value": "other", "note": "noise", "evidence": "noise"},
        {"atom": "background", "value": "other", "note": "helicopter rotor blades", "evidence": "x"}]]})
    rc, _ = T.build_clip(clip)
    others = [f for f in rc["facts"] if f["kind"] == "other"]
    assert len(others) == 1 and rc["log"]["other_dropped_gate"] == 2


def test_dsp_beats_teacher_for_code_atoms():
    clip = _clip(teacher={"description": "x", "runs": [[{"atom": "median_f0", "number": 300.0, "evidence": "300 Hz"}]]})
    rc, ov = T.build_clip(clip)
    f0 = [f for f in rc["facts"] if f["atom"] == "median_f0"]
    assert len(f0) == 1 and f0[0]["origin"] == "code"
    assert any(r["rule_id"] == "R4_dsp_beats_teacher" for r in ov)


def test_salience_items():
    meas = {"A": {"speaking_rate": 5.0, "pauses": [{"start": 1.0, "end": 1.1}, {"start": 2.0, "end": 2.4}],
                  "phrases": [{"start": 0, "end": 1, "final_move_st": 0.5, "rate": 5.2, "level_db": -10, "f0_max": 200, "f0_min": 150},
                              {"start": 1.1, "end": 2, "final_move_st": -3.0, "rate": 3.2, "level_db": -20, "f0_max": 180, "f0_min": 120}]}}
    rc, _ = T.build_clip(_clip(measurements=meas))
    atoms = [(f["atom"], tuple(f["values"])) for f in rc["facts"]]
    assert ("pause", ()) in atoms and sum(1 for a in atoms if a[0] == "pause") == 1   # 100 ms dropped
    assert ("phrase_ending", ("level",)) in atoms and ("phrase_ending", ("fall",)) in atoms
    assert ("speaking_rate", ("average",)) in atoms and ("speaking_rate", ("slow",)) in atoms   # change >= 1
    assert ("loudness", ("quieter",)) in atoms   # 10 dB below loudest
    assert ("phrase_pitch", ("highest",)) in atoms


def test_policy_view():
    r = T.resolve_scalar("median_f0", {"A": 150.0, "B": 152.0, "C": 190.0})
    f = {"c": r["c"], "numbers": r["numbers"], "lenient": {"numbers": r["lenient_numbers"]}, "values": []}
    assert T.facts_for_policy([f], "lenient")[0]["numbers"] == r["lenient_numbers"]
    assert T.facts_for_policy([f], "strict")[0]["cw"] == 0.0


if __name__ == "__main__":
    run(globals())
