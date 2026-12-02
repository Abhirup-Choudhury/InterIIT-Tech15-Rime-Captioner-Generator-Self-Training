"""Routing table (SPEC 6.2) and the checkers that decide dsp-routed atomics from an analyse() dict."""
import re
from statistics import median

from core import settings
from core.schema import CheckResult
from vendors import describe_clip

REG = describe_clip.ATOMIC_REGISTRY
TOL = settings.TOL
T = settings.TIME_TOL_S
CAP = 10  # analyse() keeps the first 10 segments and pauses


def _all(*types: str) -> list[str]:
    return [a for t in types for a in REG[t]]


ROUTE: dict[str, str] = {
    "language": "asr",
    **dict.fromkeys(["speaker_gender", "speaker_age_range", "accent_dialect", "speaker_count", "speech_mode"], "judge"),
    **dict.fromkeys([a for a in REG["source"] if a not in ("loudness_level", "loudness_stability")], "judge"),
    **dict.fromkeys(["loudness_level", "loudness_stability"], "dsp"),
    **dict.fromkeys(["onset_type", "abrupt_onset", "phrase_ending_type", "rising_intonation", "falling_intonation",
                     "phrase_final_change"], "dsp"),
    **dict.fromkeys(["glottal_cut", "staccato", "elongated_syllables"], "judge"),
    **dict.fromkeys(["median_f0", "pitch_level", "pitch_range", "pitch_rise", "pitch_fall", "pitch_contour"], "dsp"),
    **dict.fromkeys(["pitch_variability", "pitch_jump", "pitch_stability"], "judge"),
    **dict.fromkeys(["breath_group", "speaking_rate", "syllables_per_second", "rate_change", "pause_presence",
                     "pause_location", "pause_duration", "pause_frequency", "speech_duration"], "dsp"),
    **dict.fromkeys(["phonemes_per_second", "rhythm_pattern", "interval_period", "interval_regularity", "cut_off"],
                    "judge"),
    **dict.fromkeys(_all("event"), "judge"),
    **dict.fromkeys(["phone_channel", "bandwidth_limitation", "bandwidth_cutoff", "noise_floor", "hiss", "clipping",
                     "muffling"], "dsp"),
    **dict.fromkeys(["microphone_type", "codec_artifact", "distortion"], "judge"),
    **dict.fromkeys(["reverberation_presence", "dry_versus_echoey", "reverberation_strength", "room_size",
                     "reverberation_decay"], "dsp"),
    **dict.fromkeys(["reflection_characteristics", "room_type", "source_distance"], "judge"),
    **dict.fromkeys(["steady_background_sound", "acoustic_silence"], "dsp"),
    **dict.fromkeys(["no_other_events"] + [a for a in REG["other_sounds"] if a.startswith("environmental_sound_")],
                    "judge"),
    **dict.fromkeys(_all("coupling", "addressee", "subtext", "change"), "judge"),
}
PITCH_IDS = {"median_f0", "pitch_level", "pitch_range", "pitch_rise", "pitch_fall", "pitch_contour",
             "phrase_ending_type", "rising_intonation", "falling_intonation", "phrase_final_change"}
NUM_WORDS = {"no": 0, "zero": 0, "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10}


class Undecided(Exception):
    """The check cannot be decided (met=None); the message is the note."""


class ToJudge(Exception):
    """This claim needs the judge after all (route judge, met=None until M4)."""


# ------------------------------------------------------------------ helpers
def lab(a: dict) -> str:
    return (a.get("label") or "").lower().strip()


def has(text: str, *words: str) -> bool:
    return any(w in text for w in words)


def is_negative(label: str) -> bool:
    return re.match(r"(no|not|without)\b", label) is not None


def need(d: dict | None, key: str):
    """d[key], or Undecided if the measurement is missing."""
    if d is None or d.get(key) is None:
        raise Undecided(f"missing measurement {key}")
    return d[key]


def parse_value(v) -> tuple[float, float] | None:
    """'185' -> (185, 185); '50-70' -> (50, 70); anything else -> None."""
    if v is None:
        return None
    s = str(v).strip().replace("–", "-")
    if r := re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", s):
        return float(r[1]), float(r[2])
    try:
        return float(s), float(s)
    except ValueError:
        return None


def need_value(a: dict, units: tuple) -> tuple[float, float]:
    rng = parse_value(a.get("value"))
    if rng is None:
        raise Undecided("no usable value")
    if a.get("unit") not in units:
        raise Undecided(f"unit {a.get('unit')} not usable here")
    return rng


def within(x: float, rng: tuple[float, float], abs_tol: float = 0.0, rel_tol: float = 0.0) -> bool:
    lo, hi = rng
    return lo - max(abs_tol, rel_tol * abs(lo)) <= x <= hi + max(abs_tol, rel_tol * abs(hi))


def count_target(a: dict) -> int:
    """A count from value, else from a number word in the label."""
    if (rng := parse_value(a.get("value"))) is not None:
        return int(round(rng[1]))
    for w in re.findall(r"[a-z]+", lab(a)):
        if w in NUM_WORDS:
            return NUM_WORDS[w]
    raise Undecided("no count stated")


def timed(a: dict) -> bool:
    return a.get("start") is not None


def span(a: dict) -> tuple[float, float]:
    """The claim's time span widened by TIME_TOL_S on each side."""
    s = float(a["start"])
    e = float(a["end"]) if a.get("end") is not None else s
    return s - T, max(s, e) + T


def overlap(x0: float, x1: float, y0: float, y1: float) -> float:
    return min(x1, y1) - max(x0, y0)


def _beyond_cap(a: dict, items: list, end_of) -> None:
    if len(items) >= CAP and float(a["start"]) > end_of(items[-1]) + T:
        raise Undecided("beyond 10 segments/pauses")


def match_segment(a: dict, m: dict, by: str = "overlap") -> dict | None:
    """The segment a timed claim refers to: largest overlap with the widened span, or (by='start') start inside it."""
    segs, (lo, hi) = m.get("segments") or [], span(a)
    if by == "start":
        cands = [(abs(g["start_s"] - float(a["start"])), i) for i, g in enumerate(segs) if lo <= g["start_s"] <= hi]
    else:
        cands = [(-overlap(lo, hi, g["start_s"], g["end_s"]), i) for i, g in enumerate(segs)
                 if overlap(lo, hi, g["start_s"], g["end_s"]) > 0]
    if cands:
        return segs[min(cands)[1]]
    _beyond_cap(a, segs, lambda g: g["end_s"])
    return None


def pauses(m: dict) -> list[list[float]]:
    return [p for p in m.get("pauses_s") or [] if 1000 * (p[1] - p[0]) >= TOL["pause_min_ms"] - 1e-6]


def match_pause(a: dict, m: dict) -> list[float] | None:
    ps, (lo, hi) = pauses(m), span(a)
    cands = [(-overlap(lo, hi, *p), i) for i, p in enumerate(ps) if overlap(lo, hi, *p) > 0]
    if cands:
        return ps[min(cands)[1]]
    _beyond_cap(a, m.get("pauses_s") or [], lambda p: p[1])
    return None


def seg_or_last(a: dict, m: dict) -> dict | None:
    """Matched segment for a timed claim, the last segment for an untimed one."""
    if timed(a):
        return match_segment(a, m)
    segs = m.get("segments") or []
    if not segs:
        raise Undecided("no speech segments")
    return segs[-1]


def direction(label: str) -> str | None:
    """rise / fall / level from the label words, None if absent or mixed."""
    found = {d for d, ws in (("rise", ("ris", "upward", "goes up")), ("fall", ("fall", "drop", "down", "lower")),
                             ("level", ("level", "flat", "steady"))) if has(label, *ws)}
    return found.pop() if len(found) == 1 else None


def move_value(a: dict) -> tuple[float | None, str | None]:
    """A stated pitch move in semitones, applying the Hz-means-semitones correction (SPEC 4.1)."""
    rng = parse_value(a.get("value"))
    if rng is None:
        return None, None
    unit = a.get("unit")
    if unit in ("st", None):
        return abs(rng[1]), None
    if unit == "Hz" and abs(rng[1]) < TOL["semitone_hz_below"]:
        return abs(rng[1]), "unit Hz read as semitones"
    raise Undecided(f"pitch move in {unit}")


def judge_move(x: float, d: str, v: float | None) -> bool:
    if v is not None and d != "level":
        return abs(x - (v if d == "rise" else -v)) <= TOL["pitch_move_st"]
    k = TOL["final_move_st"]
    return x >= k if d == "rise" else x <= -k if d == "fall" else abs(x) <= k


def khz(a: dict) -> tuple[float, float] | None:
    """A cut-off in kHz, by magnitude: DEFAULT_UNIT says Hz, but '4.2' is 4.2 kHz and '4200' is 4200 Hz."""
    rng = parse_value(a.get("value"))
    if rng is None:
        return None
    return (rng[0] / 1000, rng[1] / 1000) if rng[1] >= 100 else rng


def cutoff_khz(channel: str) -> float | None:
    r = re.search(r"(\d+(?:\.\d+)?) kHz", channel)
    return float(r[1]) if r else None


def flip(a: dict, x: bool) -> bool:
    return not x if is_negative(lab(a)) else x


# ------------------------------------------------------------------ checkers: (atomic, m) -> (met, measured, note)
def c_loudness_level(a, m):
    """Quieter: the phrase's level vs the clip's loudest frames at or below TOL (describe_clip's own rule, so measured
    is that level). Louder: within TOL of the loudest or above the other phrases' median (measured: vs that median).
    A stated dB value is not checked: the measurements never give one, so it has no defined reference."""
    l = lab(a)
    want = "quieter" if has(l, "quiet", "soft", "fall", "drop") else "louder" if has(l, "loud", "strong") else None
    if want is None:
        raise Undecided("label not understood")
    if not timed(a):
        raise Undecided("untimed loudness level")
    g = match_segment(a, m)
    if g is None:
        return False, None, "no speech at that time"
    x = need(g, "level_db_vs_loudest")
    if want == "quieter":
        return x <= TOL["loudness_quieter_vs_loudest_db"], x, None
    others = [s["level_db_vs_loudest"] for s in m["segments"] if s is not g and s.get("level_db_vs_loudest") is not None]
    if not others:
        raise Undecided("only one segment")
    ref = median(others)
    return x >= -TOL["loudness_louder_db"] or x > ref, round(x - ref, 1), None


def c_loudness_stability(a, m):
    l, x = lab(a), need(m, "loudness_change_db")
    rng = parse_value(a.get("value"))
    tol = TOL["loudness_change_db"]
    if has(l, "steady", "constant", "stable", "consistent", "unchanged", "even", "no change", "uniform"):
        return abs(x) <= tol, x, None
    for words, sign in ((("drop", "fall", "decreas", "quieter", "fade", "softer"), -1),
                        (("rise", "increas", "louder", "grow"), 1)):
        if has(l, *words):
            ok = x * sign > 0 and (rng is None or abs(x - sign * abs(rng[1])) <= tol)
            return ok, x, None
    raise Undecided("label not understood")


def c_onset(a, m):
    l = lab(a)
    abrupt, soft = has(l, "abrupt", "sharp", "hard"), has(l, "soft", "gentle", "gradual")
    if a["atomic_id"] == "abrupt_onset" and not soft:
        abrupt = True
    if abrupt == soft:
        raise Undecided("label not understood")
    want = "abrupt" if abrupt else "soft"
    if timed(a):
        g = match_segment(a, m, by="start")
        return (False, None, "no phrase starts there") if g is None else (need(g, "onset") == want, g["onset"], None)
    vals = [g["onset"] for g in m.get("segments") or [] if g.get("onset")]
    if not vals:
        raise Undecided("missing measurement onset")
    k = sum(v == want for v in vals)
    return k > len(vals) / 2, f"{k}/{len(vals)} {want}", None


def c_phrase_end(a, m):
    default = {"rising_intonation": "rise", "falling_intonation": "fall"}.get(a["atomic_id"])
    d = direction(lab(a)) or default
    if d is None:
        raise Undecided("label not understood")
    g = seg_or_last(a, m)
    if g is None:
        return False, None, "no speech at that time"
    v, note = move_value(a)
    x = need(g, "final_pitch_move_semitones")
    if v is not None and d != "level":
        return abs(x - (v if d == "rise" else -v)) <= TOL["final_move_value_st"], x, note
    return judge_move(x, d, None), x, note


def c_f0(a, m):
    rng = need_value(a, ("Hz", None))
    if timed(a):
        g = match_segment(a, m)
        if g is None:
            return False, None, "no speech at that time"
        x = need(g, "median_pitch_hz")
    elif a["atomic_id"] == "median_f0":
        x = need(m, "median_pitch_hz")
    else:
        raise Undecided("untimed pitch level")
    return within(x, rng, rel_tol=TOL["f0_rel"]), x, None


def c_pitch_range(a, m):
    rng = need_value(a, ("st", None))
    if timed(a):
        g = match_segment(a, m)
        if g is None:
            return False, None, "no speech at that time"
        x = need(g, "range_semitones")
    else:
        x = need(m, "pitch_range_semitones")
    return within(x, rng, abs_tol=TOL["pitch_range_st"]), x, None


def c_pitch_move(a, m):
    d = "rise" if a["atomic_id"] == "pitch_rise" else "fall"
    g = seg_or_last(a, m)
    if g is None:
        return False, None, "no speech at that time"
    v, note = move_value(a)
    x = need(g, "final_pitch_move_semitones")
    return judge_move(x, d, v), x, note


def c_pitch_contour(a, m):
    d = direction(lab(a))
    if d is None:
        raise Undecided("label not understood")
    if timed(a):
        g = match_segment(a, m)
        if g is None:
            return False, None, "no speech at that time"
        segs = [g]
    else:
        segs = m.get("segments") or []
    xs = [g["final_pitch_move_semitones"] for g in segs if g.get("final_pitch_move_semitones") is not None]
    if not xs:
        raise Undecided("missing measurement final_pitch_move_semitones")
    if d == "level":
        met = all(judge_move(x, d, None) for x in xs)
    else:
        met = sum(judge_move(x, d, None) for x in xs) >= TOL["contour_share"] * len(xs)
    return met, str(xs), None


def c_breath_group(a, m):
    target, segs = count_target(a), need(m, "speech_segments_s")
    if timed(a):
        lo, hi = span(a)
        n = sum(overlap(lo, hi, s, e) > 0 for s, e in segs)
    else:
        if len(segs) >= CAP and target > CAP:
            raise Undecided("beyond 10 segments/pauses")
        n = len(segs)
    return abs(n - target) <= TOL["breath_group_count"], n, None


def c_rate(a, m):
    rng = need_value(a, ("syll_per_s", None))
    if timed(a):
        g = match_segment(a, m)
        if g is None:
            return False, None, "no speech at that time"
        x = need(g, "syllables_per_s")
    else:
        x = need(m, "syllables_per_s")
    return within(x, rng, rel_tol=TOL["rate_rel"]), x, None


def c_rate_change(a, m):
    if not timed(a):
        raise Undecided("untimed rate change")
    g = match_segment(a, m)
    if g is None:
        return False, None, "no speech at that time"
    x, rng, note = need(g, "syllables_per_s"), parse_value(a.get("value")), None
    lo, hi = TOL["rate_change_syll_range"]
    if rng and a.get("unit") == "pct" and lo <= rng[1] <= hi:
        note = "unit pct read as syllables per second"
    elif a.get("unit") != "syll_per_s":
        rng = None
    if rng:
        return within(x, rng, rel_tol=TOL["rate_rel"]), x, note
    l, mean = lab(a), need(m, "syllables_per_s")
    slow, fast = has(l, "slow", "decelerat"), has(l, "fast", "acceler", "quick", "speed")
    if slow == fast:
        raise Undecided("label not understood")
    k = TOL["rate_change_dir_rel"]
    return (x <= mean * (1 - k)) if slow else (x >= mean * (1 + k)), x, None


def c_pause_presence(a, m):
    if timed(a):
        lo, hi = span(a)
        hit = any(overlap(lo, hi, *p) > 0 for p in pauses(m))
    else:
        hit = bool(pauses(m))
    return flip(a, hit), len(pauses(m)), None


def c_pause_location(a, m):
    if not timed(a):
        raise Undecided("untimed pause location")
    lo, hi = span(a)
    return flip(a, any(overlap(lo, hi, *p) > 0 for p in pauses(m))), None, None


def c_pause_duration(a, m):
    rng = need_value(a, ("ms", "s", None))
    if a.get("unit") == "s":
        rng = (rng[0] * 1000, rng[1] * 1000)
    tol = {"abs_tol": TOL["pause_duration_ms"], "rel_tol": TOL["pause_duration_rel"]}
    if timed(a):
        p = match_pause(a, m)
        if p is None:
            return False, None, "no pause there"
        x = round(1000 * (p[1] - p[0]))
        return within(x, rng, **tol), x, None
    durs = [round(1000 * (e - s)) for s, e in pauses(m)]
    hits = [d for d in durs if within(d, rng, **tol)]
    return bool(hits), str(durs), None


def c_pause_frequency(a, m):
    target = 0 if is_negative(lab(a)) else count_target(a)
    n = len(pauses(m))
    if len(m.get("pauses_s") or []) >= CAP and target > CAP:
        raise Undecided("beyond 10 segments/pauses")
    return abs(n - target) <= TOL["pause_count"], n, None


def c_speech_duration(a, m):
    rng = need_value(a, ("s", "ms", None))
    if a.get("unit") == "ms":
        rng = (rng[0] / 1000, rng[1] / 1000)
    if timed(a):
        g = match_segment(a, m)
        if g is None:
            return False, None, "no speech at that time"
        x = need(g, "duration_ms") / 1000
    else:
        x = need(m, "duration_s")
    return within(x, rng, rel_tol=TOL["duration_rel"]), x, None


def c_phone_channel(a, m):
    ch = need(m, "channel")
    narrow = ch.startswith("narrowband")
    rng = khz(a)
    if rng is None or is_negative(lab(a)):
        return flip(a, narrow), ch, None
    c = cutoff_khz(ch)
    return narrow and c is not None and abs(c - rng[1]) <= TOL["cutoff_khz"], ch, None


def c_bandwidth_limitation(a, m):
    l, ch = lab(a), need(m, "channel")
    if is_negative(l) or has(l, "wideband", "full band", "full-band"):
        return ch.startswith("wideband"), ch, None
    if has(l, "narrowband", "telephone", "band-limit", "band limit", "limited", "cut"):
        return ch.startswith(("narrowband", "band-limited")), ch, None
    raise Undecided("label not understood")


def c_bandwidth_cutoff(a, m):
    rng, ch = khz(a), need(m, "channel")
    if rng is None:
        raise Undecided("no usable value")
    c = cutoff_khz(ch)
    if c is None:
        raise Undecided("no cut-off in measured channel")
    return within(c, rng, abs_tol=TOL["cutoff_khz"]), c, None


def c_noise_floor(a, m):
    l, bg = lab(a), need(m, "background")
    if has(l, "digital silence", "silent"):
        return bg.startswith("digital silence"), bg, None
    if a.get("unit") == "dB" and (rng := parse_value(a.get("value"))):
        x = need(m, "noise_floor_below_voice_db")
        return within(x, rng, abs_tol=TOL["noise_floor_db"]), x, None
    level = ("close to the voice level" if has(l, "close to") else
             "clearly audible" if has(l, "audible") else
             "well below the voice" if has(l, "below", "faint") else None)
    kind = ("a low hum or rumble" if has(l, "hum", "rumble") else "a broadband hiss" if has(l, "hiss") else
            "mixed background noise" if has(l, "mixed") else None)
    if level is None and kind is None:
        raise Undecided("label not understood")
    return (level is None or level in bg) and (kind is None or bg.startswith(kind)), bg, None


def c_hiss(a, m):
    bg = need(m, "background")
    return flip(a, bg.startswith("a broadband hiss")), bg, None


def c_clipping(a, m):
    x = need(m, "clipped")
    return flip(a, bool(x)), bool(x), None


def c_muffling(a, m):
    ch = need(m, "channel")
    return flip(a, ch.startswith("muffled")), ch, None


def room_of(text: str) -> str:
    return "dry" if text.startswith("dry") else "short" if text.startswith("a short") else "reverberant"


def room_label_class(label: str) -> str | None:
    """dry / short / reverberant from a space claim's label (also used for tags), None if not understood."""
    if is_negative(label) or has(label, "dry"):
        return "dry"
    if has(label, "short", "small", "slight", "faint", "mild", "brief"):
        return "short"
    if has(label, "reverb", "echo", "linger", "noticeable", "large", "hall", "audible"):
        return "reverberant"
    return None


def c_room(a, m):
    want = room_label_class(lab(a))
    if want is None:
        raise Undecided("label not understood")
    room = m.get("room")
    if room is None:
        raise Undecided("room not measured")
    return room_of(room) == want, room_of(room), None


def c_reverberation_decay(a, m):
    if (rng := parse_value(a.get("value"))) is None:
        return c_room(a, m)
    if a.get("unit") not in ("ms", None):
        raise Undecided(f"unit {a.get('unit')} not usable here")
    x = m.get("reverb_decay_ms_per_20db")
    if x is None:
        raise Undecided("room not measured")
    return within(x, rng, rel_tol=TOL["reverb_decay_rel"]), x, None


def c_steady_background(a, m):
    src = (a.get("event_label") or a.get("label") or "").lower()
    kind = "a low hum or rumble" if has(src, "hum", "rumble") else "a broadband hiss" if has(src, "hiss") else None
    if kind is None:
        raise ToJudge("background kind not measurable")
    bg = need(m, "background")
    return flip(a, bg.startswith(kind)), bg, None


def c_acoustic_silence(a, m):
    if timed(a):
        raise ToJudge("timed silence")
    bg = need(m, "background")
    return flip(a, bg.startswith("digital silence")), bg, None


CHECKERS = {
    "loudness_level": c_loudness_level, "loudness_stability": c_loudness_stability,
    "onset_type": c_onset, "abrupt_onset": c_onset,
    **dict.fromkeys(["phrase_ending_type", "rising_intonation", "falling_intonation", "phrase_final_change"],
                    c_phrase_end),
    "median_f0": c_f0, "pitch_level": c_f0, "pitch_range": c_pitch_range,
    "pitch_rise": c_pitch_move, "pitch_fall": c_pitch_move, "pitch_contour": c_pitch_contour,
    "breath_group": c_breath_group, "speaking_rate": c_rate, "syllables_per_second": c_rate,
    "rate_change": c_rate_change, "pause_presence": c_pause_presence, "pause_location": c_pause_location,
    "pause_duration": c_pause_duration, "pause_frequency": c_pause_frequency, "speech_duration": c_speech_duration,
    "phone_channel": c_phone_channel, "bandwidth_limitation": c_bandwidth_limitation,
    "bandwidth_cutoff": c_bandwidth_cutoff, "noise_floor": c_noise_floor, "hiss": c_hiss, "clipping": c_clipping,
    "muffling": c_muffling,
    **dict.fromkeys(["reverberation_presence", "dry_versus_echoey", "reverberation_strength", "room_size"], c_room),
    "reverberation_decay": c_reverberation_decay,
    "steady_background_sound": c_steady_background, "acoustic_silence": c_acoustic_silence,
}


# ------------------------------------------------------------------ entry point
def target_of(a: dict) -> str:
    parts = [a.get("label") or ""]
    if a.get("value") is not None:
        parts.append(f"{a['value']} {a.get('unit') or ''}".strip())
    if timed(a):
        parts.append(f"@{a['start']}-{a.get('end', a['start'])}")
    return " | ".join(parts)


def check(a: dict, m: dict) -> CheckResult:
    """Decide one flattened atomic against an analyse() dict."""
    route = ROUTE.get(a["atomic_id"], "none")
    base = {"check_id": a["check_id"], "atomic_id": a["atomic_id"], "item_type": a["item_type"], "target": target_of(a)}
    if route != "dsp":
        note = {"judge": "needs the judge", "asr": "decided by CER", "none": "unknown atomic_id"}[route]
        return CheckResult(**base, route=route, met=None, note=note)
    tracker = ("numpy" if m.get("praat_error") else "praat") if a["atomic_id"] in PITCH_IDS else None
    try:
        met, measured, note = CHECKERS[a["atomic_id"]](a, m)
    except ToJudge as e:
        return CheckResult(**base, route="judge", met=None, note=str(e))
    except Undecided as e:
        return CheckResult(**base, route="dsp", met=None, tracker=tracker, note=str(e))
    return CheckResult(**base, route="dsp", met=bool(met), measured=measured, tracker=tracker, note=note)
