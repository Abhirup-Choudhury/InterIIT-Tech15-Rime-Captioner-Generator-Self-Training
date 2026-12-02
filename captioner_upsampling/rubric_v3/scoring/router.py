"""False-`other` claims (prompt section 7.3): a fixed deterministic router classifies each
candidate `other`/`unmapped` claim that did not match a truth fact, then a verifier
checks it. Only evidence-backed falsity is penalised.

classes: supported | contradicted | checkable | uncheckable
checks : transcript | dsp | event_tag | none
"""
import json
import re

from configs import paths
from configs import rubric_config as RC
from scoring import normalize as N
from scoring import translit

_QUOTE = re.compile(r"[\"“”‘’']([^\"“”‘’']{2,60})[\"“”‘’']")


def _has_any(text, kws):
    return [k for k in kws if re.search(r"(?<![\w])" + re.escape(k) + r"(?![\w])", text)]


def load_calibration():
    try:
        return json.loads(paths.CALIBRATION_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def check_usable(check, calibration):
    spec = RC.CHECK_TYPES.get(check, {})
    if not spec.get("enabled"):
        return False, "disabled"
    if not RC.FALSE_OTHER["require_calibration"]:
        return True, "calibration_not_required"
    cal = calibration.get(check)
    if not cal or not cal.get("n"):
        return False, "uncalibrated"
    if cal["false_alarm"] > RC.FALSE_OTHER["max_false_alarm"]:
        return False, "false_alarm_too_high"
    return True, "calibrated"


# ------------------------------------------------------------------ routing
def route(claim, ctx):
    """ctx: {'facts': default-policy facts, 'metadata': {...}}. Returns (class, check, detail)."""
    text = N.nfc((claim.get("note") or "") + " " + (claim.get("evidence") or "")).lower()
    R = RC.ROUTER
    named_sounds = _has_any(text, R["event_tag_keywords"]) + _has_any(text, R["dsp_keywords"]["hum"])
    facts = ctx.get("facts", [])
    guarded = any(f["kind"] == "item_absence" and f["family"] == "event=any_absent" and f["cw"] > 0 for f in facts)
    if guarded and named_sounds:
        return "contradicted", "absence", {"keywords": named_sounds}
    g = next((f["values"][0] for f in facts if f["atom"] == "gender" and f["values"] and f["cw"] > 0), None)
    if g:
        for other_g, kws in R["gender_words"].items():
            if other_g != g and _has_any(text, kws):
                return "contradicted", "metadata", {"keywords": _has_any(text, kws)}
    quotes = _QUOTE.findall(N.nfc((claim.get("note") or "")))
    if quotes and _has_any(text, R["transcript_markers"]):
        return "checkable", "transcript", {"quotes": quotes}
    for sub, kws in R["dsp_keywords"].items():
        if _has_any(text, kws):
            return "checkable", "dsp", {"sub": sub}
    if _has_any(text, R["event_tag_keywords"]):
        return "checkable", "event_tag", {"labels": _has_any(text, R["event_tag_keywords"])}
    return "uncheckable", "none", {"vague": _has_any(text, R["vague_words"])}


# ------------------------------------------------------------------ verifiers
def verify_transcript(quotes, transcript):
    if not transcript:
        return None
    toks = [translit.skeleton(w) for w in N.words(transcript)]
    toks = [t for t in toks if t]
    tc = RC.TRANSCRIPT_CHECK
    checked = 0
    for q in quotes:
        for w in N.words(q):
            sk = translit.skeleton(w)
            if len(sk) < tc["min_skeleton_len"]:
                continue  # too short to check without false alarms
            checked += 1
            allow = tc["max_edit"] if len(sk) >= tc["edit_from_len"] else 0
            if not any(translit.edit_distance(sk, t) <= allow for t in toks):
                return 1.0
    return 0.0 if checked else None


def verify_dsp(sub, claim, wav):
    if wav is None:
        return None
    from dsp import measure
    from dsp.audio import window
    x, sr = wav
    w = window(x, sr, claim.get("start"), claim.get("end"))
    D = RC.DSP_CHECK
    if len(w) < sr * 0.05:
        return None
    if sub == "hum":
        pk = measure.hum_peak_db(w, sr)
        return 1.0 if pk < D["hum_absent_db"] else (0.0 if pk >= D["hum_peak_db"] else None)
    if sub == "clipping":
        fr = measure.clip_fraction(w)
        return 1.0 if fr == 0.0 and float(abs(w).max()) < 0.9 else (0.0 if fr >= D["clip_fraction_present"] else None)
    if sub == "bandwidth":
        ro = measure.rolloff_khz(w, sr)
        return 1.0 if ro > D["wideband_rolloff_khz"] else (0.0 if ro < D["narrowband_rolloff_khz"] else None)
    if sub == "silence":
        lv = measure.dbfs(w)
        return 1.0 if lv > D["speech_dbfs"] else (0.0 if lv < D["silence_dbfs"] else None)
    return None


class NullEventTagger:
    """Placeholder: no offline tagger configured -> inconclusive (OPEN 5)."""
    name = "none"

    def p_false(self, wav, start, end, label):
        return None


def get_event_tagger():
    backend = RC.CHECK_TYPES["event_tag"].get("backend")
    if backend is None:
        return NullEventTagger()
    raise NotImplementedError(f"event_tag backend {backend!r}: implement in scoring/router.py "
                              "(local weights folder), then calibrate it")


def assess(claim, ctx, calibration, tagger=None):
    """Full 7.3 decision for one unsupported candidate other claim."""
    cls, check, detail = route(claim, ctx)
    out = {"class": cls, "check": check, "detail": detail, "p_false": None, "status": None}
    if cls == "contradicted":
        out.update(p_false=1.0, status="confirmed_false")
        return out
    if cls == "uncheckable":
        out["status"] = "unverified"
        return out
    ok, why = check_usable(check, calibration)
    if check == "transcript":
        p = verify_transcript(detail["quotes"], ctx.get("transcript"))
    elif check == "dsp":
        p = verify_dsp(detail["sub"], claim, ctx.get("wav"))
    else:
        tagger = tagger or get_event_tagger()
        p = tagger.p_false(ctx.get("wav"), claim.get("start"), claim.get("end"), detail["labels"][0])
    out["p_false"] = p
    if not ok:
        out["status"] = "inconclusive_" + why
    elif p is None or p < RC.FALSE_OTHER["p_false_min"]:
        out["status"] = "inconclusive" if p is None or p > 0 else "checked_true"
    else:
        out["status"] = "confirmed_false"
    return out
