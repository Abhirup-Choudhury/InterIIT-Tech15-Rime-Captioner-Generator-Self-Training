"""Claim-level accuracy of a converter against the gold claims (main venv, CPU), for the claims the DSP renderer acts
on. A converted claim matches a gold claim when they are the same kind of fact (`FAMILY`, so pitch_fall and a falling
phrase_ending_type are the same fact), the same time (both untimed, or start and end within the scorer's time
tolerance, 0.25 s), and say the same thing: numbers within the scorer's own tolerance for that check (settings.TOL),
words in the same class as the scorer reads them (abrupt / soft, quieter / louder, dry / short / reverberant room,
noise kind and level, rise / fall / level ...).

Per gold claim: correct (matched, same content), wrong (a claim of that kind at that time, different content), missed.
Per converted claim: correct, wrong, or extra (no gold claim of that kind at that time: an extra detail the gold
conversion left out, or an invention). recall = correct / gold, precision = correct / converted."""
import collections

from . import paths  # noqa: F401
from .schema import dsp_ids

FAMILY = {
    "pause_duration": "pause_duration", "pause_location": "pause_location", "pause_presence": "pause_presence",
    "pause_frequency": "pause_frequency", "breath_group": "breath_group", "speech_duration": "speech_duration",
    "speaking_rate": "rate", "syllables_per_second": "rate", "rate_change": "rate_change",
    "median_f0": "median_f0", "pitch_level": "pitch_level", "pitch_range": "pitch_range",
    "pitch_rise": "final_move", "pitch_fall": "final_move", "phrase_ending_type": "final_move",
    "rising_intonation": "final_move", "falling_intonation": "final_move", "phrase_final_change": "final_move",
    "pitch_contour": "contour", "onset_type": "onset", "abrupt_onset": "onset",
    "loudness_level": "loudness_level", "loudness_stability": "loudness_stability",
    "reverberation_presence": "room", "dry_versus_echoey": "room", "reverberation_strength": "room", "room_size": "room",
    "reverberation_decay": "room", "noise_floor": "noise", "acoustic_silence": "noise",
    "steady_background_sound": "noise_kind", "hiss": "noise_kind",
    "phone_channel": "channel", "bandwidth_limitation": "channel", "bandwidth_cutoff": "cutoff",
    "muffling": "muffling", "clipping": "clipping"}


def _num(a):
    from relevance.checks import parse_value
    r = parse_value(a.get("value"))
    return None if r is None else (r[0] + r[1]) / 2


def content(a: dict):
    """(class, number) of a claim as the scorer reads it; None where the claim does not state it."""
    from relevance.checks import count_target, direction, has, is_negative, khz, lab, room_label_class, Undecided
    f, l, aid = FAMILY.get(a["atomic_id"]), lab(a), a["atomic_id"]
    if f == "onset":
        ab, so = has(l, "abrupt", "sharp", "hard"), has(l, "soft", "gentle", "gradual")
        return ("abrupt" if ab and not so else "soft" if so and not ab else ("abrupt" if aid == "abrupt_onset" else None)), None
    if f == "loudness_level":
        return ("quieter" if has(l, "quiet", "soft", "fall", "drop") else "louder" if has(l, "loud", "strong") else None), None
    if f == "loudness_stability":
        if has(l, "steady", "constant", "stable", "consistent", "unchanged", "even", "no change", "uniform"):
            return "constant", None
        return ("drop" if has(l, "drop", "fall", "decreas", "quieter", "fade", "softer") else
                "rise" if has(l, "rise", "increas", "louder", "grow") else None), None
    if f == "room":
        return room_label_class(l), (_num(a) if aid == "reverberation_decay" else None)
    if f == "noise":
        if has(l, "digital silence", "silent"):
            return "digital silence", None
        level = ("close" if has(l, "close to") else "audible" if has(l, "audible") else "below" if has(l, "below", "faint") else None)
        kind = ("hum" if has(l, "hum", "rumble") else "hiss" if has(l, "hiss") else "mixed" if has(l, "mixed") else None)
        return (kind, level), (_num(a) if a.get("unit") == "dB" else None)
    if f == "noise_kind":
        return ("not " if is_negative(l) else "") + ("hum" if has(l, "hum", "rumble") else "hiss" if has(l, "hiss") else "?"), None
    if f == "channel":
        if aid == "phone_channel":
            return ("wide" if is_negative(l) else "narrow"), None
        return ("wide" if is_negative(l) or has(l, "wideband", "full band", "full-band") else
                "narrow" if has(l, "narrowband", "telephone", "band-limit", "band limit", "limited", "cut") else None), None
    if f == "cutoff":
        r = khz(a)
        return None, (None if r is None else (r[0] + r[1]) / 2)
    if f == "final_move":
        d = direction(l) or {"rising_intonation": "rise", "falling_intonation": "fall", "pitch_rise": "rise",
                             "pitch_fall": "fall"}.get(aid)
        return d, _num(a)
    if f == "contour":
        return direction(l), None
    if f in ("pause_presence", "pause_location", "muffling", "clipping"):
        return ("no" if is_negative(l) else "yes"), (_num(a) if f == "pause_presence" else None)
    if f in ("breath_group", "pause_frequency"):
        try:
            return None, float(count_target(a))
        except Undecided:
            return None, None
    if f == "pause_duration" and a.get("unit") == "s":     # the scorer and the renderer read "s" as seconds
        v = _num(a)
        return None, (None if v is None else v * 1000)
    return None, _num(a)                                    # numeric families: rate, f0, level, range, durations


def tol(f: str, gold_value: float) -> float:
    from core import settings
    T = settings.TOL
    rel = lambda k: T[k] * abs(gold_value)
    return {"median_f0": rel("f0_rel"), "pitch_level": rel("f0_rel"), "pitch_range": T["pitch_range_st"],
            "final_move": T["final_move_value_st"], "rate": rel("rate_rel"), "rate_change": rel("rate_rel"),
            "pause_duration": max(T["pause_duration_ms"], rel("pause_duration_rel")), "cutoff": T["cutoff_khz"],
            "breath_group": T["breath_group_count"], "pause_frequency": T["pause_count"],
            "speech_duration": rel("duration_rel"), "room": rel("reverb_decay_rel"), "noise": T["noise_floor_db"],
            "pause_presence": 0.0}.get(f, 0.0)


def same_time(g: dict, c: dict) -> bool:
    from core import settings
    gt, ct = g.get("start") is not None, c.get("start") is not None
    if not gt and not ct:
        return True
    if gt != ct:
        return False
    T = settings.TIME_TOL_S
    return abs(g["start"] - c["start"]) <= T and abs((g.get("end") or g["start"]) - (c.get("end") or c["start"])) <= T


def same_content(f: str, g: dict, c: dict) -> bool:
    (gk, gv), (ck, cv) = content(g), content(c)
    if isinstance(gk, tuple):                               # noise: (kind, level), each compared when both state it
        if any(x is not None and y is not None and x != y for x, y in zip(gk, ck or (None, None))):
            return False
    elif gk is not None and ck is not None and gk != ck:
        return False
    elif gk is not None and ck is None:
        return False
    if gv is not None:
        return cv is not None and abs(cv - gv) <= tol(f, gv) + 1e-9
    return True


def compare_item(gold: list[dict], conv: list[dict]) -> dict:
    """Match one item's converted DSP claims to its gold DSP claims (greedy, one to one, correct matches first)."""
    D = dsp_ids()
    gold = [a for a in gold if a["atomic_id"] in D and a["atomic_id"] in FAMILY]
    conv = [a for a in conv if a["atomic_id"] in D and a["atomic_id"] in FAMILY]
    used, res = set(), {"gold": [], "conv": []}
    status_c = {}
    for want_correct in (True, False):
        for gi, g in enumerate(gold):
            if any(r[0] == gi for r in res["gold"]):
                continue
            f = FAMILY[g["atomic_id"]]
            for ci, c in enumerate(conv):
                if ci in used or FAMILY[c["atomic_id"]] != f or not same_time(g, c):
                    continue
                ok = same_content(f, g, c)
                if ok != want_correct:
                    continue
                used.add(ci)
                res["gold"].append((gi, "correct" if ok else "wrong"))
                status_c[ci] = "correct" if ok else "wrong"
                break
    got = dict(res["gold"])
    return {"gold": [(D[g["atomic_id"]], FAMILY[g["atomic_id"]], got.get(gi, "missed")) for gi, g in enumerate(gold)],
            "conv": [(D[c["atomic_id"]], FAMILY[c["atomic_id"]], status_c.get(ci, "extra")) for ci, c in enumerate(conv)]}


def summarize(results: list[dict]) -> dict:
    """recall / precision / wrong / missed / extra, overall and per DSP group."""
    def block(gs, cs):
        g, c = collections.Counter(x[-1] for x in gs), collections.Counter(x[-1] for x in cs)
        ng, nc = sum(g.values()), sum(c.values())
        return {"gold": ng, "converted": nc, "correct": g["correct"], "wrong": g["wrong"], "missed": g["missed"],
                "extra": c["extra"], "recall": round(g["correct"] / ng, 3) if ng else None,
                "precision": round(c["correct"] / nc, 3) if nc else None}
    G = [x for r in results for x in r["gold"]]
    C = [x for r in results for x in r["conv"]]
    out = {"overall": block(G, C), "by_group": {}}
    for grp in sorted({x[0] for x in G + C}):
        out["by_group"][grp] = block([x for x in G if x[0] == grp], [x for x in C if x[0] == grp])
    return out
