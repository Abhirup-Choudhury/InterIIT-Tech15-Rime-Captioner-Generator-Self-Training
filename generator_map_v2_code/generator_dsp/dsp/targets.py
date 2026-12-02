"""Which DSP-checkable claims a signal fails: generator_eval's own check() on the scorer's own measurement, so
"failing" here means exactly "failing in the eval". Claims are grouped by the action that can fix them."""
from . import paths  # noqa: F401
from relevance import checks as C

GROUPS = {
    "timeline": ("pause_presence", "pause_location", "pause_duration", "pause_frequency", "breath_group",
                 "speech_duration", "speaking_rate", "syllables_per_second", "rate_change"),
    "pitch": ("median_f0", "pitch_level", "pitch_range", "pitch_rise", "pitch_fall", "pitch_contour",
              "phrase_ending_type", "rising_intonation", "falling_intonation", "phrase_final_change"),
    "onset": ("onset_type", "abrupt_onset"),
    "loudness": ("loudness_level", "loudness_stability"),
    "room": ("reverberation_presence", "dry_versus_echoey", "reverberation_strength", "room_size",
             "reverberation_decay"),
    "noise": ("noise_floor", "hiss", "steady_background_sound", "acoustic_silence"),
    "channel": ("phone_channel", "bandwidth_limitation", "bandwidth_cutoff", "muffling", "clipping"),
}
ORDER = ["timeline", "pitch", "onset", "loudness", "room", "noise", "channel"]     # voice -> room -> noise -> line
GROUP_OF = {a: g for g, ids in GROUPS.items() for a in ids}


def results(atomics: list[dict], m: dict) -> list[tuple[dict, bool | None]]:
    """(atomic, met) for every DSP-routed atomic (met None = undecided)."""
    out = []
    for a in atomics:
        if C.ROUTE.get(a["atomic_id"]) != "dsp":
            continue
        r = C.check(a, m)
        if r.route == "dsp":
            out.append((a, r.met))
    return out


def failing(atomics: list[dict], m: dict, group: str) -> list[dict]:
    return [a for a, met in results(atomics, m) if met is False and GROUP_OF.get(a["atomic_id"]) == group]


def tally(atomics: list[dict], m: dict) -> dict:
    """{group: [met, decided, total]} over the DSP atomics."""
    out = {g: [0, 0, 0] for g in GROUPS}
    for a, met in results(atomics, m):
        g = GROUP_OF.get(a["atomic_id"])
        if g is None:
            continue
        out[g][2] += 1
        if met is not None:
            out[g][1] += 1
            out[g][0] += bool(met)
    return out
