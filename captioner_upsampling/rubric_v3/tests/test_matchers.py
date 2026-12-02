"""Matching rules (prompt 7.1)."""
from scoring import matchers as M
from scoring import truth as T
from tests._harness import claim, fact, run


def test_number_tolerances():
    f = fact("median_f0", numbers=[200.0])
    assert M.match_label(claim("median_f0", number=220.0), f) == "stated"       # 12% of 200 = 24
    assert M.match_label(claim("median_f0", number=245.0), f) == "near"         # within 2x
    assert M.match_label(claim("median_f0", number=260.0), f) == "contradicted"
    assert M.tolerance("median_f0", 50.0) == 10.0                              # min 10 Hz
    assert M.tolerance("pause", 300.0) == 150.0                                # min 150 ms
    assert M.tolerance("pitch_range", 9.0) == 2.0


def test_phrase_ending_direction():
    f = fact("phrase_ending", ["fall"], [-2.0], start=0.0, end=2.0)
    assert M.match_label(claim("phrase_ending", value="fall", number=-2.5, start=0.5, end=1.9), f) == "stated"
    assert M.match_label(claim("phrase_ending", value="rise", number=2.0, start=0.5, end=1.9), f) == "contradicted"
    # direction only (no number): at most near
    assert M.match_label(claim("phrase_ending", value="fall", start=0.5, end=1.9), f) == "near"
    # fall~level near pair
    assert M.match_label(claim("phrase_ending", value="level", start=0.5, end=1.9), f) == "near"


def test_ordinals_and_near_pairs():
    f = fact("speaking_rate", ["average"])
    assert M.match_label(claim("speaking_rate", value="slow"), f) == "near"
    assert M.match_label(claim("speaking_rate", value="average"), f) == "stated"
    n = fact("noise", ["digital_silence"])
    assert M.match_label(claim("noise", value="clearly_audible"), n) == "contradicted"   # two steps
    sm = fact("speech_mode", ["spontaneous"])
    assert M.match_label(claim("speech_mode", value="conversation"), sm) == "near"
    assert M.match_label(claim("speech_mode", value="read"), sm) == "contradicted"
    ag = fact("age_group", ["30-45"])
    assert M.match_label(claim("age_group", value="45-60"), ag) == "near"
    assert M.match_label(claim("age_group", value="60+"), ag) == "contradicted"


def test_purpose_mismatch_scores_zero():
    f = fact("purpose", ["corpus_reading"])
    lab = M.match_label(claim("purpose", value="explaining"), f)
    assert lab == "mismatch" and M.credit(lab) == 0.0


def test_word_only_and_class_atoms():
    rate = fact("speaking_rate", ["average"], [4.5])
    assert M.match_label(claim("speaking_rate", value="average"), rate) == "near"      # word only
    noise = fact("noise", ["well_below_voice"], [45.0])
    assert M.match_label(claim("noise", value="well_below_voice"), noise) == "stated"   # class = full
    assert M.match_label(claim("noise", number=50.0), noise) == "stated"                # 6 dB tol
    assert M.match_label(claim("noise", number=56.0), noise) == "near"


def test_level_and_count():
    vq = fact("voice_quality", ["breathy"], level="slight")
    assert M.match_label(claim("voice_quality", value="breathy", level="clear"), vq) == "near"
    assert M.match_label(claim("voice_quality", value="breathy", level="slight"), vq) == "stated"
    bg = fact("breath_group", count=5)
    assert M.match_label(claim("breath_group", count=5), bg) == "stated"
    assert M.match_label(claim("breath_group", count=6), bg) == "near"
    assert M.match_label(claim("breath_group", count=8), bg) == "contradicted"


def test_time_rules():
    f = fact("event", ["laugh"], start=5.6, end=6.4)
    assert M.match_label(claim("event", value="laugh", start=5.4, end=6.6), f) == "stated"   # +-0.25 pad
    assert M.match_label(claim("event", value="laugh"), f) == "unplaced"
    assert M.match_label(claim("event", value="laugh", start=1.0, end=1.5), f) == "mistimed"
    assert M.match_label(claim("event", value="cough", start=1.0, end=1.5), f) is None       # not about it
    g = fact("median_f0", numbers=[200.0])
    assert M.match_label(claim("median_f0", number=200.0, start=1.0, end=2.0), g, duration=10) is None
    assert M.match_label(claim("median_f0", number=200.0, start=0.0, end=10.0), g, duration=10) == "stated"


def test_hedged_and_polarity():
    f = fact("voice_quality", ["creaky"])
    assert M.match_label(claim("voice_quality", value="creaky", hedged=True), f) == "hedged"
    assert M.match_label(claim("voice_quality", value="creaky", polarity="absent"), f) == "contradicted"
    a = fact("voice_quality", ["creaky"], polarity="absent")
    assert M.match_label(claim("voice_quality", value="creaky", polarity="absent"), a) == "stated"
    assert M.match_label(claim("voice_quality", value="creaky"), a) == "contradicted"


def test_other_true_value_not_contradiction():
    f = fact("voice_quality", ["modal"])
    assert M.match_label(claim("voice_quality", value="breathy"), f, other_true_values={"modal", "breathy"}) is None
    assert M.match_label(claim("voice_quality", value="creaky"), f, other_true_values={"modal", "breathy"}) == "contradicted"


def test_classes():
    assert T.noise_classes(45.0) == ["well_below_voice"]
    assert T.noise_classes(40.0) == ["well_below_voice", "clearly_audible"]   # within 6 dB of 36
    assert T.noise_classes(58.0) == ["digital_silence", "well_below_voice"]
    assert T.noise_classes(10.0) == ["close_to_voice"]
    assert T.bandwidth_class(3.4) == "narrowband" and T.bandwidth_class(4.0) == "wideband"
    assert T.bandwidth_class(7.0) == "wideband"     # band-limited but not phone
    assert T.reverb_class(40) == "none" and T.reverb_class(120) == "short" and T.reverb_class(300) == "audible"


def test_age_buckets():
    assert T.age_bucket([31, 36]) == "30-45"
    assert T.age_bucket([58, 66]) == "60+"          # larger share
    assert T.age_bucket([25, 35]) == "18-30"        # tie -> lower
    assert T.age_bucket(33) == "30-45"
    assert T.age_bucket([28, 40]) == "30-45"


def test_strict_variant_credits():
    assert M.credit("near", strict=True) == 0.0 and M.credit("unplaced", strict=True) == 0.0
    assert M.credit("stated", strict=True) == 1.0 and M.credit("contradicted", strict=True) == -1.0


if __name__ == "__main__":
    run(globals())
