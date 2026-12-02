"""Rubric v3.0.0 configuration. EVERY rule, number, weight, threshold and word list
used by the scorer lives here (or in the registry file). Scoring code must not
hard-code any of them. `config_hash()` is stamped on every output; changing anything
here invalidates previously built rubrics (scripts.build_gt must be re-run).

Items marked OPEN are undecided (prompt section 12): the stated default is
implemented behind a flag and listed in the final report.
Items marked ASSUMED are values this package had to choose because the source
repo was not available; verify them against the old v2.0.1 config."""
import hashlib
import json

from configs import paths

RUBRIC_VERSION = "3.0.0"

# --------------------------------------------------------------------------- types
TYPE_WEIGHTS = {
    "speaker": 2, "source": 2, "morphology": 3, "pitch": 2, "timing": 3, "event": 3,
    "other_sounds": 3, "channel": 2, "space": 2, "coupling": 2, "addressee": 2,
    "subtext": 2, "change": 2,
}
TYPE_AXIS = {
    "speaker": "voice", "source": "voice", "morphology": "voice", "pitch": "voice",
    "timing": "voice", "event": "voice", "channel": "recording", "space": "recording",
    "other_sounds": "recording", "coupling": "recording", "addressee": "intent",
    "subtext": "intent", "change": "intent",
}

# Atom -> parent item type (decided with the team; section 4).
ATOM_TYPE = {
    "language": "speaker", "gender": "speaker", "age_group": "speaker",
    "speech_mode": "speaker", "accent": "speaker",
    "voice_quality": "source", "timbre": "source", "loudness": "source",
    "onset": "morphology", "phrase_ending": "morphology",
    "median_f0": "pitch", "pitch_range": "pitch", "phrase_pitch": "pitch",
    "pause": "timing", "breath_group": "timing", "speaking_rate": "timing",
    "event": "event",
    "background": "other_sounds",
    "bandwidth": "channel", "noise": "channel", "artifact": "channel",
    "reverb": "space", "room": "space",
    "reaction_to_noise": "coupling",
    "addressee": "addressee",
    "purpose": "subtext", "affect": "subtext",
    "emphasis": "morphology",       # OPEN 2 resolved: real 3.2 registry puts emphasis on the morphology axis (B_voice)
    "change": "change",
    # 'articulation' has no default: it is split by value below.
}
# (atom, value, polarity) -> type. polarity None = any. These create their own families.
VALUE_TYPE_OVERRIDES = [
    {"atom": "articulation", "value": "lengthened", "polarity": None, "type": "morphology", "family": "articulation=lengthened"},
    {"atom": "articulation", "value": "cut_off", "polarity": None, "type": "timing", "family": "articulation=cut_off"},
    {"atom": "event", "value": "any", "polarity": "absent", "type": "other_sounds", "family": "event=any_absent"},
]
# OPEN 2: 'relaxed' is a voice_quality value in this registry, so it is already 'source'.

# unmapped claims: the type is read from the note. Keywords -> type. Axis-only notes
# (e.g. "intent") cannot be placed in a single type: they are ignored and counted.
UNMAPPED_TYPE_KEYWORDS = {
    "speaker": "speaker", "source": "source", "morphology": "morphology", "pitch": "pitch",
    "timing": "timing", "event": "event", "other sounds": "other_sounds",
    "other_sounds": "other_sounds", "channel": "channel", "space": "space",
    "coupling": "coupling", "addressee": "addressee", "subtext": "subtext", "change": "change",
}

# --------------------------------------------------------------------------- credits
CREDITS = {
    "stated": 1.0, "near": 0.5, "unplaced": 0.5, "missed": 0.0, "hedged": 0.0,
    "mistimed": 0.0, "contradicted": -1.0,
}
STRICT_VARIANT_CREDITS = dict(CREDITS, near=0.0, unplaced=0.0)
DIRECTION_ONLY_CREDIT = 0.5     # e.g. "pitch falls" with no number
WORD_ONLY_CREDIT = 0.5          # e.g. "slow" when the truth also has a number
# class atoms: noise/reverb/bandwidth are compared by class, so a class word is a full answer
WORD_FULL_CREDIT_ATOMS = ["noise", "reverb", "bandwidth"]
SPAN_PAD_S = 0.25
DESCRIPTION_MAX_WORDS = 300
MIN_CLIPS_PER_TYPE = 3          # fewer clips -> "not exercised"

# --------------------------------------------------------------------------- enums
ORDINALS = {
    "noise": ["digital_silence", "well_below_voice", "clearly_audible", "close_to_voice"],
    "reverb": ["none", "short", "audible"],
    "speaking_rate": ["slow", "average", "fast"],
    "timbre": ["dark", "neutral", "bright"],
    "loudness": ["quieter", "stable", "louder"],
    "age_group": ["18-30", "30-45", "45-60", "60+"],
}
LEVEL_ORDINAL = ["slight", "clear"]
LEVEL_ATOMS = ["voice_quality", "background"]
NEAR_PAIRS = {
    "speech_mode": [["spontaneous", "conversation"]],
    "phrase_ending": [["fall", "level"]],
    "purpose": [],                  # OPEN 1: purpose near pairs not defined yet
}
ZERO_ON_MISMATCH_ATOMS = ["purpose"]   # subjective intent: mismatch = 0, not -1

# --------------------------------------------------------------------------- numbers
# kind rel: tol = max(rel*|true|, min); kind abs: tol = abs
TOLERANCES = {
    "median_f0": {"kind": "rel", "rel": 0.12, "min": 10.0},
    "phrase_pitch": {"kind": "rel", "rel": 0.12, "min": 10.0},
    "pitch_range": {"kind": "abs", "abs": 2.0},
    "phrase_ending": {"kind": "abs", "abs": 2.0, "check_sign": True},
    "speaking_rate": {"kind": "abs", "abs": 1.0},
    "pause": {"kind": "rel", "rel": 0.25, "min": 150.0},
    "noise": {"kind": "abs", "abs": 6.0},
    "loudness": {"kind": "abs", "abs": 6.0},
    "reverb": {"kind": "rel", "rel": 0.25, "min": 150.0},
    "bandwidth": {"kind": "rel", "rel": 0.12, "min": 0.0},
}
NUMBER_NEAR_FACTOR = 2.0        # within 2x tolerance -> near
COUNT_RULE = {"rel": 0.15, "abs_min": 0.5, "near_off_by": 1}

NOISE_CLASS_THRESHOLDS = [      # voice-to-background dB, checked top-down: value >= min
    {"class": "digital_silence", "min": 60.0},
    {"class": "well_below_voice", "min": 36.0},
    {"class": "clearly_audible", "min": 18.0},
    {"class": "close_to_voice", "min": float("-inf")},
]
NOISE_BOUNDARY_DB = 6.0
REVERB_CLASS_THRESHOLDS_MS = {"none_below": 60.0, "short_below": 250.0}   # else audible
NARROWBAND_MAX_KHZ = 4.0        # narrowband only below ~4 kHz cut-off
RATE_CLASS_THRESHOLDS = {"slow_below": 3.5, "fast_above": 5.5}            # ASSUMED (syll/s)

AGE_BUCKETS = [
    {"name": "18-30", "lo": 18, "hi": 30}, {"name": "30-45", "lo": 30, "hi": 45},
    {"name": "45-60", "lo": 45, "hi": 60}, {"name": "60+", "lo": 60, "hi": 120},
]
AGE_STRADDLE_RULE = "larger_share_tie_lower"   # OPEN 3

SPEECH_MODE_FROM_SCENARIO = {"extempore": "spontaneous", "read": "read", "conversation": "conversation"}

# --------------------------------------------------------------------------- salience
SALIENCE = {
    "quiet_phrase_db": 9.0,          # phrase >= 9 dB below loudest -> 'quieter' item
    "final_move_st": 1.0,            # |final move| >= 1 st -> rise/fall, else level
    "rate_change": 1.0,              # per-phrase rate item if |phrase - overall| >= 1 syll/s
    "loudness_stable_db": 3.0,       # overall level range < 3 dB -> 'stable'
    "pause_min_ms": 200.0,           # pauses below this are not items
    "min_phrases_for_phrase_pitch": 2,
    "min_breath_groups_for_count": 2,
}

# --------------------------------------------------------------------------- absence
# Item-level absence facts: credited +1 only if the candidate made the same absence
# claim and no contrary claim; contrary claim = -1; silence = 0.
ITEM_ABSENCE = {
    "event=any_absent": {
        "contrary": [
            {"atom": "event", "values": ["laugh", "throat_or_cough", "tone", "any", "other"]},
            {"atom": "background", "values": None},     # None = any value
            {"atom": "unmapped", "values": None, "type": "other_sounds"},
        ],
    },
    "change": {"contrary": [{"atom": "change", "values": None}]},
}
ABSENCE_GUARD_TYPES = ["other_sounds", "change"]   # contradicted-other check (7.3) uses these

# --------------------------------------------------------------------------- rime22k adapter (data/sources.py)
RIME22K_ADAPTER = {
    # stored channel label -> bandwidth kHz. "wideband: no band limit" has no number: use this value (> narrowband max)
    "wideband_khz": 8.0,
    # labels whose number is a real cut-off (sharp band limit); other labels with a number stay wideband
    "cutoff_label_prefixes": ["narrowband", "band-limited"],
    # labels that say nothing about the band edge (muffled = artifact, not bandwidth): no bandwidth fact
    "skip_label_prefixes": ["muffled"],
    # source B = the captioner-prompt measurement (td/measure.py). rolloff_khz is a 99.5 % energy quantile,
    # NOT a band cut-off, so it is never used as bandwidth truth.
    "b_keys": {"median_f0": "median_f0_hz", "pitch_range": "pitch_range_st", "noise_db": "snr_db"},
    "b_use_pauses": True,
    "language_codes": {"hindi": "hi", "tamil": "ta"},
}

# --------------------------------------------------------------------------- truth
TRUTH = {
    "agreement_min_group": 2,
    "set_valued_c": 0.5,
    "single_source_c": 1.0,
    "policies": ["strict", "default", "lenient"],
    "default_policy": "default",
    "lenient_set_c": 1.0,
    "SKIP_HEDGED": True,              # TRUTH_SKIP_HEDGED
    "dsp_margin": 0.3,                # DSP_MARGIN: DSP beats teacher
    "credit_teacher_alternative": False,   # teacher value logged as alternative, not credited
    "dsp_source_order": ["A", "B", "C"],
}
TRUTH_SKIP_HEDGED = TRUTH["SKIP_HEDGED"]
# metadata vs DSP: drop the metadata item if the DSP estimate contradicts by a large margin
METADATA_DSP_CONFLICT = {"gender": {"male_max_f0": 220.0, "female_min_f0": 120.0}}   # ASSUMED
# heard atoms: share of teacher runs containing the claim -> c
CONSISTENCY_TIERS = [{"min_share": 0.66, "c": 1.0}, {"min_share": 0.34, "c": 0.5}, {"min_share": 0.0, "c": 0.0}]
TEACHER_MATCH_TIME_TOL_S = 0.5      # two teacher claims are "the same" if spans differ by <= this

# --------------------------------------------------------------------------- other
OTHER = {
    "cap": 0.5,
    "relation_scores": {"same": 1.0, "compatible": 1.0, "vaguer": 0.5, "near": 0.5,
                        "different": 0.0, "not_stated": 0.0, "hedged": 0.0},
    "unplaced_factor": 0.5,
    "mistimed_factor": 0.0,
    "strict_requires_s": 1.0,        # strict variant: 0.5 only when s == 1
    "supported_min_s": 0.5,          # a candidate other claim with s >= this is 'supported'
    "gate": {"min_content_words": 2, "require_grounded": True, "min_grounded_share": 0.5},
    "rate_target": 0.10,
    "top_notes": 20,
}
TEMPLATE_LABELS = ["other", "unknown", "misc", "something", "sound", "noise", "voice",
                   "n/a", "none", "unclear", "various", "other sound", "some sound"]
STOPWORDS = sorted(set("""a an the of to in on at for with and or but is are was were be been
being it its this that these those there here as by from into over under about around very
some any each every no not nothing else so than then also just only quite rather slightly
clip voice speaker speech sound sounds""".split()))

# --------------------------------------------------------------------------- false other (7.3)
FALSE_OTHER = {
    "penalty_per_unit": 0.5,
    "p_false_min": 0.8,
    "max_false_alarm": 0.05,
    "type_floor": -1.0,              # type net credit >= type_floor * type weight
    "require_calibration": True,     # uncalibrated check types are forced inconclusive
}
CHECK_TYPES = {
    "transcript": {"enabled": True, "deterministic": True},
    "dsp": {"enabled": True, "deterministic": True},
    "event_tag": {"enabled": True, "deterministic": False, "backend": None},   # OPEN 5
    "none": {"enabled": False},
}
# fixed rule router (deterministic). Keywords that mark a claim as concrete/checkable.
ROUTER = {
    "backend": "rules",                       # "rules" or "llm" (cached, temperature 0)
    "dsp_keywords": {
        "hum": ["hum", "mains", "50 hz", "60 hz", "buzz"],
        "clipping": ["clipping", "clipped", "clips"],
        "bandwidth": ["narrowband", "band-limited", "band limited", "telephone band", "phone band"],
        "silence": ["silence", "silent", "dead air"],
    },
    "event_tag_keywords": ["door", "horn", "clap", "bell", "music", "cough", "laugh",
                           "whistle", "dog", "bark", "phone ring", "ringtone", "siren", "knock"],
    "transcript_markers": ["says", "said", "word", "words", "name", "utters", "pronounces"],
    "vague_words": ["warm", "pleasant", "reflective", "nice", "calm", "friendly", "soothing",
                    "engaging", "natural", "expressive", "gentle", "sincere"],
    "gender_words": {"male": ["man", "male", "boy", "masculine"],
                     "female": ["woman", "female", "girl", "feminine"]},
}
DSP_CHECK = {
    "hum_peak_db": 12.0,            # peak at 50/60/100/120 Hz this far above neighbours = hum present
    "hum_absent_db": 3.0,           # below this = hum clearly absent
    "clip_fraction_present": 0.001,
    "clip_level": 0.99,
    "silence_dbfs": -60.0,
    "speech_dbfs": -40.0,
    "narrowband_rolloff_khz": 4.0,
    "wideband_rolloff_khz": 6.0,
}
TRANSCRIPT_CHECK = {"min_skeleton_len": 3, "max_edit": 1, "edit_from_len": 4}

# --------------------------------------------------------------------------- existing penalties
# numerator-only, magnitude x unit family weight of the type. ASSUMED magnitudes.
EXISTING_PENALTIES = {
    "second_speaker": {"type": "speaker", "magnitude": 1.0},
    "pause_in_speech": {"type": "timing", "magnitude": 0.5},
    "sound_in_silence": {"type": "event", "magnitude": 0.5},
    "planted": {"magnitude": 1.0},
}
PLANTED = {
    "per_clip": 2,
    "kinds": [
        {"atom": "event", "values": ["laugh", "throat_or_cough", "tone"], "timed": True, "span_s": 0.6},
        {"atom": "background", "values": ["music", "traffic", "voices"], "timed": False},
    ],
}
SOUND_IN_SILENCE_EXEMPT_EVENTS = ["breath", "filled_pause"]
SECOND_SPEAKER = {"assume_single_speaker": True,
                  "keywords": ["second speaker", "two speakers", "another speaker", "another voice",
                               "a second voice", "other speaker", "dialogue between"]}

# --------------------------------------------------------------------------- stats
BOOTSTRAP = {"n": 10000, "seed": 12345, "ci": 0.95}
HOLM_ALPHA = 0.05

CONTROLS = {
    "empty": {"expected": 0.0},
    "generic": {"expected": 0.0,
                "text": "Someone is speaking in this recording. The audio contains speech."},
    "golden": {"min_ok": 6.0},
    "golden_converted_max_gap": 0.5,
}

CONVERTER = {
    "prompt_version": "v7",          # OPEN 6: final prompt version read from here
    "backend": "cache_or_fallback",  # converter_api | hf_local | cache_only | cache_or_fallback
    "model": "Qwen3-8B",
    "groups": ["A1_prosody", "A2_speaker_channel", "B_voice", "C_sounds", "D_intent"],
}


# --------------------------------------------------------------------------- old-format shim
# Old {item_type, atomics:[{label,...}]} prediction files: label -> v3 (atom, value).
# PARTIAL: extend from the old configs/atom_registry.json. Unknown labels are dropped
# and listed by scripts.check_preds.
OLD_LABEL_MAP = {
    "rhetorical_emphasis": {"atom": "emphasis"},
    "strain:relaxed": {"atom": "voice_quality", "value": "relaxed"},
    "relaxed": {"atom": "voice_quality", "value": "relaxed"},
    "modal": {"atom": "voice_quality", "value": "modal"},
    "breathy": {"atom": "voice_quality", "value": "breathy"},
    "creaky": {"atom": "voice_quality", "value": "creaky"},
    "laugh": {"atom": "event", "value": "laugh"},
    "breath": {"atom": "event", "value": "breath"},
    "inhale": {"atom": "event", "value": "breath"},
    "cough": {"atom": "event", "value": "throat_or_cough"},
    "filled_pause": {"atom": "event", "value": "filled_pause"},
    "nothing_else": {"atom": "event", "value": "any", "polarity": "absent"},
    "pause": {"atom": "pause"},
    "breath_group": {"atom": "breath_group"},
    "narrowband": {"atom": "bandwidth", "value": "narrowband"},
    "wideband": {"atom": "bandwidth", "value": "wideband"},
    "no_reverb": {"atom": "reverb", "value": "none"},
    "male": {"atom": "gender", "value": "male"},
    "female": {"atom": "gender", "value": "female"},
    "read_speech": {"atom": "speech_mode", "value": "read"},
    "addressed_to_nobody": {"atom": "addressee", "value": "none"},
    "corpus_reading": {"atom": "purpose", "value": "corpus_reading"},
}

# --------------------------------------------------------------------------- hashing
def _registry_versions():
    with open(paths.ATOMS_FILE, encoding="utf-8") as f:
        reg = json.load(f)
    return reg.get("schema_version"), reg.get("api_schema_version")


def as_dict():
    reg_v, api_v = _registry_versions()
    keys = [k for k in globals() if k.isupper()]
    d = {k: globals()[k] for k in sorted(keys)}
    d["REGISTRY_VERSION"] = reg_v
    d["API_SCHEMA_VERSION"] = api_v
    with open(paths.ATOMS_FILE, "rb") as f:
        d["REGISTRY_SHA256"] = hashlib.sha256(f.read()).hexdigest()
    return d


def _default(o):
    if isinstance(o, float) and o in (float("inf"), float("-inf")):
        return str(o)
    raise TypeError(type(o))


def config_hash():
    blob = json.dumps(as_dict(), sort_keys=True, default=str, ensure_ascii=True)
    return "v3-" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
