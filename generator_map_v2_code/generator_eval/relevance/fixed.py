"""The four fixed natural-speech checks of every sample (SPEC 11): tool flags plus the judge's answers.
A requested phenomenon is never an artefact. Each flag is True / False / None (cannot be computed)."""
import numpy as np

from core import settings
from core.schema import CheckResult
from metrics.cer import cer, normalise
from relevance.checks import TOL, Undecided, count_target, is_negative, parse_value, within

SR = 16000
EVENT_TYPES = ("event", "other_sounds")


def _asked(atomics: list[dict], ids: tuple, words: tuple = ()) -> bool:
    """The description asks for it: a non-negative atomic with one of these ids (and, if given, one of the words)."""
    return any(a["atomic_id"] in ids and not is_negative((a.get("label") or "").lower())
               and (not words or any(w in (a.get("label") or "").lower() for w in words)) for a in atomics)


def flag_clipping(atomics: list[dict], m: dict) -> bool | None:
    if m.get("clipped") is None:
        return None
    return bool(m["clipped"]) and not _asked(atomics, ("clipping",))


def flag_zero_run(atomics: list[dict], m: dict, y16k: np.ndarray) -> bool | None:
    """An exact-zero run over ZERO_RUN_MS between the first and last speech segment (digital silence not asked for)."""
    if _asked(atomics, ("acoustic_silence",)) or _asked(atomics, ("noise_floor",), ("digital silence",)):
        return False
    segs = m.get("speech_segments_s") or []
    if not segs:
        return None
    zero = np.concatenate([[0], (y16k[int(segs[0][0] * SR): int(segs[-1][1] * SR)] == 0).astype(int), [0]])
    edges = np.flatnonzero(np.diff(zero))
    longest = int((edges[1::2] - edges[::2]).max()) if len(edges) else 0
    return longest > settings.ZERO_RUN_MS * SR / 1000


def flag_truncation(atomics: list[dict], ref_text: str | None, hyp_text: str | None) -> bool | None:
    """CER on the last two words of the text above TRUNCATION_CER (a cut-off asked for is not flagged)."""
    if _asked(atomics, ("cut_off",)):
        return False
    if ref_text is None or hyp_text is None:
        return None
    last2 = lambda t: " ".join(normalise(t).split()[-2:])
    c = cer(last2(ref_text), last2(hyp_text))
    return None if c is None else c > settings.TRUNCATION_CER


def flag_long_pause(atomics: list[dict], m: dict) -> bool:
    """An internal pause over LONG_PAUSE_S that no pause_duration claim asks for."""
    asked = []
    for a in atomics:
        if a["atomic_id"] == "pause_duration" and (rng := parse_value(a.get("value"))):
            asked.append((rng[0] * 1000, rng[1] * 1000) if a.get("unit") == "s" else rng)
    tol = {"abs_tol": TOL["pause_duration_ms"], "rel_tol": TOL["pause_duration_rel"]}
    for s, e in m.get("pauses_s") or []:
        dur = 1000 * (e - s)
        if dur > 1000 * settings.LONG_PAUSE_S and not any(within(dur, rng, **tol) for rng in asked):
            return True
    return False


def _combine(flags: dict[str, bool | None], judge_ok: bool | None) -> tuple[bool | None, str | None]:
    """Not met if a flag fires or the judge objects; met only if every flag is False and the judge agrees."""
    fired = [k for k, v in flags.items() if v]
    if fired:
        return False, "flag: " + ", ".join(fired)
    if judge_ok is False:
        return False, "judge"
    unknown = [k for k, v in flags.items() if v is None] + (["judge"] if judge_ok is None else [])
    return (None, "undecided: " + ", ".join(unknown)) if unknown else (True, None)


def _speakers(atomics: list[dict]) -> int:
    for a in atomics:
        if a["atomic_id"] == "speaker_count":
            try:
                return count_target(a)
            except Undecided:
                pass
    return 1


def fixed_checks(atomics: list[dict], m: dict, y16k: np.ndarray, ref_text: str | None, hyp_text: str | None,
                 judge: dict[str, bool | None] | None) -> list[CheckResult]:
    """judge: the fixed.<name> answers of judge_sample by name (True = yes), or None when the sample is not judged."""
    ans = judge or {}
    artefacts = ans.get("no_artefacts")                 # the question asks whether there ARE artefacts
    checks = {
        "no_artefacts": ({"clipping": flag_clipping(atomics, m), "zero_run": flag_zero_run(atomics, m, y16k),
                          "truncation": flag_truncation(atomics, ref_text, hyp_text)},
                         None if artefacts is None else not artefacts),
        "one_voice": ({}, ans.get("one_voice")),
        "natural_timing": ({"long_pause": flag_long_pause(atomics, m)}, ans.get("natural_timing")),
        "events_real": ({}, ans.get("events_real")),
    }
    if _speakers(atomics) > 1:
        del checks["one_voice"]
    if not any(a["item_type"] in EVENT_TYPES and a["atomic_id"] != "no_other_events"
               and not is_negative((a.get("label") or "").lower()) for a in atomics):
        del checks["events_real"]
    out = []
    for name, (flags, judge_ok) in checks.items():
        met, note = _combine(flags, judge_ok)
        out.append(CheckResult(check_id=f"fixed.{name}", atomic_id=name, item_type="fixed", route="fixed", met=met,
                               measured=str(flags) if flags else None, note=note))
    return out


def judge_answers(results: list[CheckResult]) -> dict[str, bool | None]:
    """The fixed.<name> answers out of judge_sample's results."""
    return {r.atomic_id: r.met for r in results if r.check_id.startswith("fixed.")}
