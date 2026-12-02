import pytest

from scoring import score


def row(met, route="dsp", atomic_id="median_f0", item_type="pitch", clip_id="c1"):
    return {"met": met, "route": route, "atomic_id": atomic_id, "item_type": item_type, "clip_id": clip_id}


def test_shares_met_notmet_none_met():
    pess, opt = score.shares([True, False, None, True])
    assert pess == pytest.approx(0.50) and opt == pytest.approx(2 / 3)
    assert round(opt, 2) == 0.67
    assert score.shares([]) == (None, None) and score.shares([None]) == (0.0, None)


def test_points_example():
    p = score.points(0.62, None, 3.4, 0.12)
    assert p["relevance"] == pytest.approx(3.10) and p["diversity"] == pytest.approx(0.68)
    assert p["intelligibility"] == pytest.approx(0.88) and p["naturalness"] is None
    assert score.points(None, None, None, 1.7) == {"relevance": None, "naturalness": None, "diversity": None,
                                                   "intelligibility": 0.0}


def test_pooled_share_with_and_without_fixed():
    rows = [row(True), row(False), row(None, "judge"), row(False, "fixed", "no_artefacts", "fixed")]
    assert score.pooled_share(rows) == (pytest.approx(0.25), pytest.approx(1 / 3))
    assert score.pooled_share(rows, fixed=False) == (pytest.approx(1 / 3), pytest.approx(0.5))


def test_sample_passes_rules():
    assert score.sample_passes(1.0, "strict") and not score.sample_passes(0.95, "strict")
    assert score.sample_passes(0.8, "0.8") and not score.sample_passes(None, "0.8")


def test_weak_areas_sorted_with_examples():
    rows = [row(False, clip_id=f"c{i}") for i in range(5)] + [row(True)] + \
           [row(False, "judge", "voice_quality", "source", "c9"), row(None, "judge", "voice_quality", "source")]
    w = score.weak_areas(rows)
    assert [r["atomic_id"] for r in w] == ["median_f0", "voice_quality"]
    assert w[0]["failed"] == 5 and w[0]["checks"] == 6 and w[0]["examples"] == "c0 c1 c2"
    assert w[1]["met_rate"] == 0.0


def test_per_atomic_table():
    t = score.per_atomic_table([row(True), row(None), row(False, "judge", "voice_quality", "source")])
    f0 = next(r for r in t if r["atomic_id"] == "median_f0")
    assert f0["checks"] == 2 and f0["met_rate_pess"] == 0.5 and f0["met_rate_opt"] == 1.0 and f0["none_rate"] == 0.5


def chk(clip_id, k, check_id, met, route="judge", note=None, atomic_id="speaker_gender"):
    return {"clip_id": clip_id, "k": k, "check_id": check_id, "atomic_id": atomic_id, "route": route, "met": met,
            "note": note}


def smp(clip_id, k, judged, broken=False):
    return {"clip_id": clip_id, "k": k, "judged": judged, "broken": broken, "rejected": None}


def test_expected_mets_copies_judged_siblings():
    samples = [smp("a", 0, True), smp("a", 1, True), smp("a", 2, False), smp("a", 3, False, broken=True)]
    rows = [chk("a", 0, "001.g", True), chk("a", 1, "001.g", False),                    # siblings disagree: 0.5
            chk("a", 0, "fixed.one_voice", True, "fixed", atomic_id="one_voice"),
            chk("a", 1, "fixed.one_voice", False, "fixed", "flag: x", atomic_id="one_voice"),  # own flag: no info
            chk("a", 2, "001.g", None, note="not judged (profile)"),
            chk("a", 2, "fixed.one_voice", None, "fixed", "undecided: judge", atomic_id="one_voice"),
            chk("a", 2, "000.f0", True, "dsp", atomic_id="median_f0"),
            chk("a", 2, "002.x", None, "dsp", "label not understood", atomic_id="median_f0"),   # stays pessimistic
            chk("a", 3, "fixed.one_voice", None, "fixed", "undecided: judge", atomic_id="one_voice")]  # broken
    assert score.expected_mets(rows, samples)[4:] == [0.5, 1.0, 1.0, 0.0, 0.0]


def test_expected_mets_falls_back_to_run_rate():
    samples = [smp("a", 0, True), smp("b", 0, False), smp("b", 1, False)]   # b's judged sample was broken / rejected
    rows = [chk("a", 0, "003.g", False), chk("b", 1, "001.g", None, note="not judged (profile)"),
            chk("b", 1, "002.age", None, note="not judged (profile)", atomic_id="speaker_age_range")]
    assert score.expected_mets(rows, samples)[1:] == [0.0, 0.0]          # gender from a's rate; age: no data at all
    rows[0]["met"] = True
    assert score.expected_mets(rows, samples)[1] == 1.0


def test_sibling_agreement():
    samples = [smp("a", 0, True), smp("a", 1, True), smp("a", 2, False)]
    rows = [chk("a", 0, "001.g", True), chk("a", 1, "001.g", True), chk("a", 0, "002.g", True),
            chk("a", 1, "002.g", None), chk("a", 2, "001.g", None, note="not judged (profile)")]
    assert score.sibling_agreement(rows, samples) == pytest.approx(0.5)
    assert score.sibling_agreement(rows, samples[:1]) is None
