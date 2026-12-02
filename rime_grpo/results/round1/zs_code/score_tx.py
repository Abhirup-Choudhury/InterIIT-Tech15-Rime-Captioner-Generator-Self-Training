"""Rule scorer for the transform dev set: each description is checked against the KNOWN change of its clip.

    python score_tx.py --truth dev_tx/truth.jsonl --after zs_out_tx/captions_raw.jsonl --out score
                       [--before zs_out_before/captions_raw.jsonl] [--lid-after lid_tx/asr.jsonl]
                       [--lid-before lid_before/asr.jsonl] [--code <folder with zs_common.py>]

Rime-style rubric, built from truth.jsonl (notebook 03), one rubric per clip:
  true items     every clip: language, gender (Speaker). Plus by group:
                   vocal_event / sound_event  the category is named; the category is placed in time inside the event
                                              span widened by 0.25 s on each side (Rime's rule for timed items)
                   noise                      background type (babble / music / noise); level fits the SNR
                   room                       reverberation present; its strength fits the band (moderate / strong)
                   phone                      telephone / narrowband channel
                   pitch                      median pitch in Hz within 1 semitone of the shifted voice (Praat)
  contradictions the description asserts the opposite of a true item (other gender or language, "no laughter",
                 "Nothing else happens" with the event never named, "dry, no audible room tail" on a room clip,
                 "wideband" on a phone clip, the background denied, a pitch more than 2 semitones off)
  false items    an event category asserted that did not happen (the 500 base clips are event-free in the golden
                 claims; on an event clip, another category than the inserted one)
  clip score     max(0, stated - contradicted - false) / true items; rubric score = mean over clips (Rime: points
                 = 10 x the mean), 95% bootstrap CI over clips (1000 resamples, seed 2026)
An item counts as stated only when the description commits to it: a negated mention ("no laughs, clicks or inhales")
is a denial, a hedged one ("possibly a cough", "a cough or a laugh") counts as not stated and is never penalised.

Views: "final" = the description zs_run wrote (MOSS's text + the measured sentences written by code; what would be
submitted), "moss" = MOSS's own text (moss_text), so the report can show what the code-written DSP sentences added
or removed. With --before (the 420 original clips captioned the same way), the claim table per group shows whether a
claim appeared only after the change, only before it, in both or in neither.

Outputs in --out: summary.md, summary.json, items.jsonl (every verdict with its evidence sentence and whether that
sentence came from MOSS or from code), errors.csv, audit.csv (60 verdicts for a human check), by_clip.csv,
results_round0.csv (mid-term results format). CPU only; frozen before the Kaggle run (tuned on golden data only).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

SEED = 2026
TOL_S = 0.25
PITCH_OK_ST, PITCH_WRONG_ST = 1.0, 2.0
PHONE_MAX_HZ = 4500.0

# ------------------------------------------------------------------------------------------------- vocabulary
VOCAL_CATS = ("laughing", "coughing", "sneezing", "breathing")
SOUND_CATS = ("car_horn", "clock_alarm", "dog", "door_wood_knock", "keyboard_typing")
EVENT_RE = {
    "laughing": r"\blaugh\w*|\bchuckl\w*|\bgiggl\w*",
    "coughing": r"\bcough\w*",
    "sneezing": r"\bsneez\w*|\bachoo\b",
    # an audible breath as an event; not "breath group(s)", "breathy", "gathers breath", "natural breathing gaps"
    "breathing": (r"\binhal\w*|\bexhal\w*|\bsigh(?:s|ed|ing)?\b|\bgasp\w*|\bpanting\b|\bin-?breaths?\b|"
                  r"\bintake of breath|\bbreath(?:es|ed)? (?:in|out)\b|"
                  r"\b(?:audible|loud|heavy|sharp|deep|noisy|quick|short|long|rapid|sudden) (?:breath(?:s|ing)?|in-?breaths?)\b"
                  r"(?![\s-]*groups?)|\bbreathing (?:sounds?|noises?)\b|\bbreath sounds?\b"),
    "car_horn": r"\bhorns?\b|\bhonk\w*",
    "clock_alarm": r"\balarm\w*|\bbeep\w*|\bbleep\w*|\bringing\b|\bbuzzer\w*|\bchim(?:e|es|ing)\b",
    # bare nouns (dog, door, keyboard) only with a sound word in the clause: "her fondness for dogs" is content
    "dog": r"\bbark\w*|\bwoof\w*|\byelp\w*|\bgrowl\w*|\bwhimper\w*|\bdogs?\b(?=[^.;]*\b(?:sound|audible|heard|background|noise|bark))",
    "door_wood_knock": (r"\bknock\w*|\brap(?:s|ping)\b|"
                        r"\bdoors?\b(?=[^.;]*\b(?:sound|audible|heard|background|noise|clos|slam|bang|thud|\d+(?:\.\d+)?\s*s\b))"),
    "keyboard_typing": (r"\btyping\b|\bkeystroke\w*|\bkeys?\s+(?:click|tap)\w*|\bclick\w*\s+(?:of\s+)?keys\b|"
                        r"\bkeyboard\b(?=[^.;]*\b(?:sound|audible|heard|background|noise|click|tap|\d+(?:\.\d+)?\s*s\b))"),
}
EVENT_RX = {k: re.compile(v, re.I) for k, v in EVENT_RE.items()}
GENERIC_NO_EVENT = re.compile(
    r"\bnothing else (?:happens|occurs|is heard|can be heard)|\bno (?:other |further |distinct |notable |audible |specific "
    r"|discrete |separate |additional |clear |obvious )*(?:vocal |non-speech |nonspeech |background |other |sound |acoustic )?"
    r"(?:events?|sounds?|interruptions?)\b|\bnothing interrupts\b", re.I)

BG_TYPE_RE = {
    "babble": (r"\bbabble\w*|\bchatter\w*|\bmurmur\w*|\bcrowd\w*|\bconversations?\b|\bhubbub|"
               r"\b(?:other|background|distant|second|another|several|multiple|overlapping)\s+(?:voices?|speakers?|people|"
               r"talkers?|speech|talking|conversations?)|\bvoices?\s+(?:in the background|behind|underneath)|"
               r"\bpeople\s+(?:talking|speaking|chatting)|\b(?:tv|television|radio)\b"),
    "music": (r"\bmusic\w*|\bmelod\w*|\bsongs?\b|\bsinging\b|\binstrument\w*|\bpiano\b|\bguitar\w*|\bdrums?\b|"
              r"\bviolin\w*|\bflute\w*|\borchestr\w*|\bstrings\b|\bsitar\b|\btabla\b|\bharmonium\b"),
    "noise": (r"\bnoise\b|\bnoisy\b|\bhiss\w*|\bhum\b|\bhumming\b|\brumbl\w*|\bbuzz\w*|\bstatic\b|\bwhir\w*|\bfan\b|"
              r"\bwind\b|\brain\b|\btraffic\b|\bengines?\b|\bmachine\w*|\bclatter\w*|\bwater\b|\bbirds?\b|\bchirp\w*|"
              r"\bambien\w*|\bbackground sounds?\b|\bdin\b|\bdrone\b|\bwhoosh\w*"),
}
BG_TYPE_RX = {k: re.compile(v, re.I) for k, v in BG_TYPE_RE.items()}
BG_DENY = re.compile(r"\bdigital silence\b|\bno (?:audible |background |noticeable )*(?:noise floor|background|noise)\b|"
                     r"\bsilent background\b|\bclean background\b|\bnoise-free\b|\bwithout (?:any )?(?:background )?noise\b|"
                     r"\bno other sounds\b", re.I)
LEVEL_RX = {
    "loud": re.compile(r"close to the voice|as loud as|nearly as loud|almost as loud|\bcompet\w*|\bmask\w*|\bdrown\w*|"
                       r"\bloud\b|\bprominent\w*|\bdominat\w*|\bheavy\b|\bstrong\b|\bhigh[- ]level\b|\bvery noisy\b|"
                       r"\bat the voice level\b|\bon par with\b|\brivals?\b", re.I),
    "quiet": re.compile(r"well below|\bfaint\w*|\bbarely\b|\blow[- ]level\b|\blow background\b|\bsoft\b|\bquiet\b|"
                        r"\bsubtle\w*|\bslight\w*|\blight\b|\bfar below\b|\bdistant\b|\bunobtrusive\b", re.I),
    "audible": re.compile(r"\baudible\b|\bnoticeabl\w*|\bmoderate\w*|\bunder the voice|\bbeneath the voice|"
                          r"\bbehind the voice|\bpresent\b", re.I),
}
LEVEL_OK = {5: {"loud"}, 10: {"loud", "audible"}, 20: {"audible", "quiet"}}
LEVEL_BAD = {5: {"quiet"}, 10: {"quiet"}, 20: {"loud"}}

REVERB_POS = re.compile(r"\breverb\w*|\becho\w*|\broom tail\b|\btail\b(?! of (?:digital )?silence)|\blinger\w*|\bhall\b|\bcavernous\b|\bhollow\b|"
                        r"\bboomy\b|\broomy\b|\b(?:early|bright|hard|strong|audible|wall|room|short) reflections?\b|"
                        r"\breflections? (?:off|from)\b|\bspacious\b|\bchurch\b|\bauditorium\b|"
                        r"\bbathroom\b|\btiled\b|\bstairwell\b|\bwarehouse\b|\bempty room\b|\blarge room\b|\bbig room\b", re.I)
REVERB_DENY = re.compile(r"\bdry\b|\bdead (?:room|acoustics?)\b|\btreated room\b|\banechoic\b|\bstops cleanly\b|"
                         r"\bacoustically dead\b", re.I)
ROOM_CONTEXT = re.compile(r"\broom\b|\bspace\b|\bacoustic\w*|\breverb\w*|\btail\b|\brecording\b|\benvironment\b|"
                          r"\bstops cleanly\b|\bechoes?\b", re.I)
STRENGTH_RX = {
    "strong": re.compile(r"audible reverberation|\blinger\w*|\bstrong\w*|\bheav\w*|\blong\b|\bpronounced\b|\becho\w*|"
                         r"\bhall\b|\bcavernous\b|\blarge\b|\bbig\b|\bspacious\b|\bchurch\b|\bauditorium\b|\bwarehouse\b|"
                         r"\bstairwell\b|\bconsiderable\b|\bsignificant\b|\bmarked\b|\bvery reverberant\b|\bwash\w*", re.I),
    "moderate": re.compile(r"short (?:room )?tail|short reverb\w*|\bsmall room\b|\bslight\w*|\blight\b|\bmild\w*|"
                           r"\bsome reverb\w*|\bminimal\b|\bnegligible\b|\bsubtle\w*|\bmodest\w*|\bmoderate\w*|\bbrief\w*|\bshort reflections?\b|"
                           r"\bsmall\b|\blittle\b|\bfaint\w*|\bshort\b", re.I),
}
# a phone channel, not phone content ("functions available on a phone") nor pitch ("within a narrow band")
PHONE_POS = re.compile(r"\btelephon\w*|\b(?:mobile |cell ?|smart ?)?phone[- ](?:call|line|channel|quality|band|codec|"
                       r"recording|connection|speaker|audio)\b|\bmobile (?:call|line|channel|recording|connection)\b|"
                       r"\b(?:over|through|via) (?:a|the) (?:mobile |cell ?)?(?:phone|telephone)\b|\bcell ?phone\b|"
                       r"\bnarrow[- ]?band\w*(?! of)|\b300\s*(?:hz)?\s*[-–]\s*3[,.]?400\b|\bwalkie\b|\bvoip\b", re.I)
NARROW_PITCH = re.compile(r"(?:within|in) (?:a|its|the|their|his|her) (?:very |fairly |relatively )?narrow[- ]?band", re.I)
NOT_PHONE_BAND = re.compile(r"\bmuffl\w*|\bno sharp cut-?off\b|\bwithout (?:a |harsh |sharp )?cut-?offs?\b", re.I)
PITCH_CTX = re.compile(r"\bpitch\b|\bsemitones?\b|\bf0\b", re.I)
PHONE_DENY = re.compile(r"\bwide[- ]?band\b|\bno band[- ]?limit\w*|\bfull[- ]?band\w*|\bhigh[- ]fidelity\b|\bhi-?fi\b|"
                        r"\bstudio[- ]quality\b|\bfull[- ]range\b", re.I)
BAND_CTX = re.compile(r"band[- ]?limit\w*|cut[- ]?off|cuts? off|limited to|bandwidth|rolls? off|nothing above|"
                      r"no energy above|up to", re.I)
FREQ = re.compile(r"(\d+(?:[.,]\d+)?)\s*(k?hz)\b", re.I)
PITCH_RX = re.compile(r"\b(median\s+)?(?:pitch|f0|fundamental(?:\s+frequency)?)\b[^.;]{0,30}?(\d{2,3}(?:\.\d+)?)\s*hz", re.I)

NEG = re.compile(r"\b(?:no|not|without|nothing|none|never|neither|nor|absent|lacks?|lacking|devoid|free of|free from|"
                 r"hardly any|barely any)\b|n't\b", re.I)
ENUM = re.compile(r"\b(?:such as|like|including|e\.g\.|or|nor|either|whether)\b", re.I)
# negation after the mention: "reverberation tails are absent", "tails vanish instantly"; or a minimising adjective
POST_NEG = re.compile(r"^\s*(?:\w+\s+){0,2}(?:(?:is|are|was|were)\s+(?:absent|missing|not)|vanish\w*|absent)\b", re.I)
BOUND = re.compile(r"\b(?:but|except|apart from|other than|besides|aside from|save for|however|although|though|whereas|"
                   r"yet|then|while|until|followed by|instead|beyond)\b|;|:|—|\s–\s|,\s+and\b|,\s+with\b|"
                   r",\s+(?:one|a|an|two|three|several|some|plus)\b|\band (?:one|a|an|two|three)\b", re.I)
HEDGE = re.compile(r"\b(?:maybe|perhaps|possibl[ey]|might|may be|may have|could be|could have|seems?|seemingly|"
                   r"appears? to|likely|probably|unclear|uncertain|ambiguous)\b", re.I)
SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])|\n+")
TIME_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?\s*(?:–|—|-|to|and|until|till)\s*(\d+(?:\.\d+)?)\s*"
                        r"(?:s|sec|secs|seconds)\b", re.I)
TIME_POINT = re.compile(r"(?<![\d.–—-])(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b(?!\s*(?:long|-long|in duration))", re.I)
DURATION_BEFORE = re.compile(r"(?:lasting|for|duration of|takes|about|a|an|one|each|of)\s*$", re.I)

AXIS = {"language": "speaker", "gender": "speaker", "vocal_event": "event", "vocal_event_time": "event",
        "sound_event": "other_sounds", "sound_event_time": "other_sounds", "noise_type": "other_sounds",
        "noise_level": "other_sounds", "reverb": "space", "reverb_strength": "space", "phone": "channel",
        "pitch": "pitch", "invented_event": "event", "wrong_event": "event"}


# ------------------------------------------------------------------------------------------------- text helpers
def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT.split(text or "") if s and s.strip()]


def negated(scope: str, after: str = "") -> bool:
    """A negator governs the end of `scope` (the clause before a mention): in the same comma segment, or earlier when
    the mention sits in a list the negator opens ('no vocal events such as laughs, clicks, or inhales'; 'no laughter,
    inhalations, clicks, or other vocal events'), but not across a comma into a new phrase ('no band limit, set in a
    room with audible reverberation'). `after` = the rest of the mention's clause."""
    words = scope.split()
    if len(words) > 16:
        scope = " ".join(words[-16:])
    segs = scope.split(",")
    if NEG.search(segs[-1]):
        return True
    for j in range(len(segs) - 2, -1, -1):
        m = None
        for m in NEG.finditer(segs[j]):
            pass
        if m:
            rest = segs[j][m.end():] + "," + ",".join(segs[j + 1:]) + after[:60]
            mids = segs[j + 1:-1] + ([segs[-1]] if segs[-1].strip() else [])
            return bool(ENUM.search(rest)) and all(len(x.split()) <= 4 for x in mids)
    return False


def polarity(sent: str, start: int, end: int) -> str:
    """'neg' when a negator governs the mention (see negated), 'hedge' when a hedge word sits in its clause, else
    'pos'."""
    before = sent[:start]
    cut = 0
    for m in BOUND.finditer(before):
        cut = m.end()
    scope = before[cut:]
    after = sent[end:end + 80]
    nb = BOUND.search(after)
    after = after[:nb.start()] if nb else after
    if negated(scope, after) or POST_NEG.match(after):
        return "neg"
    if HEDGE.search(scope) or HEDGE.search(after):
        return "hedge"
    return "pos"


def mentions(sents: list[str], rx: re.Pattern) -> list[dict]:
    out = []
    for i, s in enumerate(sents):
        for m in rx.finditer(s):
            out.append({"i": i, "sent": s, "start": m.start(), "end": m.end(), "word": m.group(0),
                        "pol": polarity(s, m.start(), m.end())})
    return out


def times_in(sent: str) -> list[tuple[float, float]]:
    """Times stated in a sentence, as (a, b) spans: ranges '12.1–13.0 s', points 'at 12 s' -> (12, 12). Numbers in
    ms and durations ('a 0.6 s sneeze', 'lasting 2 s', '2 s long') are left out."""
    out, used = [], []
    for m in TIME_RANGE.finditer(sent):
        a, b = float(m.group(1)), float(m.group(2))
        if b >= a:
            out.append((a, b)); used.append((m.start(), m.end()))
    for m in TIME_POINT.finditer(sent):
        if any(u0 <= m.start() < u1 for u0, u1 in used):
            continue
        if DURATION_BEFORE.search(sent[max(0, m.start() - 14):m.start()]):
            continue
        t = float(m.group(1))
        out.append((t, t))
    return out


def inside(span, s, e, tol=TOL_S) -> bool:
    return span[0] >= s - tol and span[1] <= e + tol


def freqs_hz(sent: str) -> list[float]:
    out = []
    for m in FREQ.finditer(sent):
        v = float(m.group(1).replace(",", "."))
        out.append(v * 1000 if m.group(2).lower() == "khz" else v)
    return out


# ------------------------------------------------------------------------------------------------- readers
_Z = None


def load_z(code_dir=None):
    """zs_common (kaggle_zeroshot) for read_language / read_gender, as zs_run reads them back."""
    global _Z
    if _Z is None:
        here = Path(__file__).resolve().parent
        for d in [code_dir, here, here.parent / "kaggle_zeroshot" / "code"]:
            if d and (Path(d) / "zs_common.py").is_file() and str(d) not in sys.path:
                sys.path.insert(0, str(d))
        import zs_common as Z
        _Z = Z
    return _Z


QUOTED = re.compile(r"\"[^\"]{0,80}\"|“[^”]{0,80}”|‘[^’]{0,80}’")


def unquote(s: str) -> str:
    """Quoted words ("keyboard", "typing") are content, not sounds: blanked, same length (positions kept)."""
    return QUOTED.sub(lambda m: " " * len(m.group(0)), s)


def event_detect(sents: list[str]) -> dict:
    """Per category: stated (pos), denied (neg), hedged; alternatives joined by 'or' in one sentence are hedges."""
    uq = [unquote(s) for s in sents]
    found = {c: mentions(uq, EVENT_RX[c]) for c in EVENT_RX}
    for ms in found.values():                       # evidence = the sentence as written
        for m in ms:
            m["sent"] = sents[m["i"]]
    by_sent = collections.defaultdict(list)
    for c, ms in found.items():
        for m in ms:
            by_sent[m["i"]].append((c, m))
    for i, cms in by_sent.items():
        cats = {c for c, _ in cms}
        if len(cats) > 1:
            s = sents[i]
            pos = sorted((m["start"], c) for c, m in cms)
            for (p1, c1), (p2, c2) in zip(pos, pos[1:]):
                if c1 != c2 and re.search(r"\bor\b", s[p1:p2], re.I):
                    for c, m in cms:
                        if c in (c1, c2) and m["pol"] == "pos":
                            m["pol"] = "hedge"
    return found


def first_pos(ms):
    return next((m for m in ms if m["pol"] == "pos"), None)


def reverb_detect(sents):
    """(all mentions, positive mentions, denials): 'reverberation', 'room tail' ... vs 'dry', 'no audible room tail'."""
    ms = mentions(sents, REVERB_POS)
    pos = [m for m in ms if m["pol"] == "pos"]
    deny = [m for m in ms if m["pol"] == "neg"] + [
        {"sent": s} for s in sents if REVERB_DENY.search(s) and ROOM_CONTEXT.search(s)
        and not any(m["pol"] == "pos" and m["sent"] == s for m in ms)]
    return ms, pos, deny


def phone_detect(sents):
    """(first telephone / narrowband sentence, first wideband sentence). A band limit counts as narrowband when the
    highest frequency it names is <= 4.5 kHz ('cut off sharply near 3.4 kHz', '300-3400 Hz')."""
    pos_s, deny_s = None, None
    for s in sents:
        wide = PHONE_DENY.search(s)
        if wide and polarity(s, wide.start(), wide.end()) == "pos":
            deny_s = deny_s or s
            continue
        ms = [m for m in PHONE_POS.finditer(s) if not (m.group(0).lower().startswith("narrow") and NARROW_PITCH.search(s))]
        if any(polarity(s, m.start(), m.end()) == "pos" for m in ms):
            pos_s = pos_s or s
            continue
        if BAND_CTX.search(s) and not NOT_PHONE_BAND.search(s) and not PITCH_CTX.search(s):
            fs = [f for f in freqs_hz(s) if f >= 1500]          # band edges, not pitch values
            if fs and max(fs) < PHONE_MAX_HZ:
                pos_s = pos_s or s
    return pos_s, deny_s


# ------------------------------------------------------------------------------------------------- one clip
def item(iid, verdict, evidence=None, note=None):
    return {"item": iid, "axis": AXIS[iid], "verdict": verdict, "evidence": evidence, "note": note}


def score_text(text: str, t: dict, code_dir=None) -> dict:
    """All rubric items of one clip for one text. verdicts: stated / not_stated / hedged / contradicted (true items),
    asserted / clear (false items)."""
    Z = load_z(code_dir)
    sents = sentences(text)
    items = []

    # ---- Speaker: language, gender (read back as zs_run / the golden describe() do)
    lang = Z.read_language(text or "")
    true_lang = t["language"].title()
    if lang == "unknown":
        items.append(item("language", "not_stated"))
    else:
        items.append(item("language", "stated" if lang == true_lang else "contradicted", sents[0] if sents else None,
                          lang))
    g = Z.read_gender(text or "")
    true_g = t["gender"].lower()
    if g is None:
        items.append(item("gender", "not_stated"))
    else:
        gm = re.search(r"\b(woman|female|girl|lady|man|male|boy)\b", text, re.I)
        ev = next((s for s in sents if gm and gm.group(0) in s), None)
        items.append(item("gender", "stated" if g == true_g else "contradicted", ev, g))

    ev = event_detect(sents)
    stated_cats = {c for c, ms in ev.items() if first_pos(ms)}
    group = t["group"]

    # ---- events
    if group in ("vocal_event", "sound_event"):
        e = t["events"][0]
        cat = e["category"]
        iid = group
        ms = ev[cat]
        pos = [m for m in ms if m["pol"] == "pos"]
        neg = [m for m in ms if m["pol"] == "neg"]
        generic = [s for s in sents if GENERIC_NO_EVENT.search(s)]
        if pos:
            items.append(item(iid, "stated", pos[0]["sent"], pos[0]["word"]))
        elif neg:
            items.append(item(iid, "contradicted", neg[0]["sent"], "denied"))
        elif generic:
            items.append(item(iid, "contradicted", generic[0], "nothing else happens / no events"))
        elif any(m["pol"] == "hedge" for m in ms):
            items.append(item(iid, "hedged", next(m["sent"] for m in ms if m["pol"] == "hedge")))
        else:
            items.append(item(iid, "not_stated"))
        # timed: the category placed inside the span (+-0.25 s), in the sentence that names it
        hit, placed = None, None
        for m in pos:
            ts = times_in(m["sent"])
            if ts:
                placed = placed or (m["sent"], ts)
                if any(inside(x, e["start_s"], e["end_s"]) for x in ts):
                    hit = m["sent"]
                    break
        if hit:
            items.append(item(iid + "_time", "stated", hit, f"{e['start_s']}-{e['end_s']} s"))
        elif items[-1]["verdict"] == "contradicted":
            items.append(item(iid + "_time", "contradicted", items[-1]["evidence"], "event denied"))
        elif placed:
            items.append(item(iid + "_time", "not_stated", placed[0],
                              f"placed at {placed[1]}, true {e['start_s']}-{e['end_s']} s"))
        else:
            items.append(item(iid + "_time", "not_stated", pos[0]["sent"] if pos else None,
                              "no time" if pos else None))
        wrong = sorted(stated_cats - {cat})
        items.append(item("wrong_event", "asserted" if wrong else "clear",
                          first_pos(ev[wrong[0]])["sent"] if wrong else None, ",".join(wrong) or None))
    else:
        inv = sorted(stated_cats)
        items.append(item("invented_event", "asserted" if inv else "clear",
                          first_pos(ev[inv[0]])["sent"] if inv else None, ",".join(inv) or None))

    # ---- noise: type + level
    if group == "noise":
        n = t["noise"]
        typ, snr = n["type"], int(n["snr_db"])
        ms = mentions(sents, BG_TYPE_RX[typ])
        pos = first_pos(ms)
        deny = [s for s in sents if BG_DENY.search(s)]
        if pos and deny:
            items.append(item("noise_type", "mixed", pos["sent"], "also denies a background: " + deny[0]))
        elif pos:
            items.append(item("noise_type", "stated", pos["sent"], pos["word"]))
        elif deny or any(m["pol"] == "neg" for m in ms):
            items.append(item("noise_type", "contradicted", (deny or [next(m["sent"] for m in ms if m["pol"] == "neg")])[0],
                              "background denied"))
        elif any(m["pol"] == "hedge" for m in ms):
            items.append(item("noise_type", "hedged"))
        else:
            items.append(item("noise_type", "not_stated"))
        bg = [m for k in BG_TYPE_RX for m in mentions(sents, BG_TYPE_RX[k]) if m["pol"] == "pos"]
        bg_sents = list(dict.fromkeys(m["sent"] for m in bg))
        classes = {}
        for s in bg_sents:
            for c in ("loud", "quiet", "audible"):          # the first that matches decides the sentence's level
                if LEVEL_RX[c].search(s):
                    classes.setdefault(c, s)
                    break
        ok = [c for c in classes if c in LEVEL_OK[snr]]
        bad = [c for c in classes if c in LEVEL_BAD[snr]]
        if ok:
            items.append(item("noise_level", "stated", classes[ok[0]], f"{ok[0]} at {snr} dB"))
        elif bad:
            items.append(item("noise_level", "contradicted", classes[bad[0]], f"{bad[0]} at {snr} dB"))
        elif deny:
            items.append(item("noise_level", "contradicted", deny[0], "background denied"))
        else:
            items.append(item("noise_level", "not_stated", None, ",".join(classes) or None))

    # ---- room: presence + strength
    if group == "room":
        band = t["room"]["band"]
        ms, pos, deny = reverb_detect(sents)
        if pos and deny:
            items.append(item("reverb", "mixed", pos[0]["sent"], "also says dry: " + deny[0]["sent"]))
        elif pos:
            items.append(item("reverb", "stated", pos[0]["sent"], pos[0]["word"]))
        elif deny:
            items.append(item("reverb", "contradicted", deny[0]["sent"], "dry / no room tail"))
        elif any(m["pol"] == "hedge" for m in ms):
            items.append(item("reverb", "hedged"))
        else:
            items.append(item("reverb", "not_stated"))
        strength = None
        for m in pos:
            for c in ("strong", "moderate") if band == "strong" else ("moderate", "strong"):
                if STRENGTH_RX[c].search(m["sent"]):
                    strength = strength or (c, m["sent"])
        if strength and strength[0] == band:
            items.append(item("reverb_strength", "stated", strength[1], band))
        elif items[-1]["verdict"] == "contradicted":
            items.append(item("reverb_strength", "contradicted", items[-1]["evidence"], "dry / no room tail"))
        else:
            items.append(item("reverb_strength", "not_stated", strength[1] if strength else None,
                              f"said {strength[0]}, true {band}" if strength else None))

    # ---- phone
    if group == "phone":
        pos_s, deny_s = phone_detect(sents)
        if pos_s and deny_s:                       # says both: no credit, no penalty
            items.append(item("phone", "mixed", pos_s, "also says wideband: " + deny_s))
        elif pos_s:
            items.append(item("phone", "stated", pos_s))
        elif deny_s:
            items.append(item("phone", "contradicted", deny_s, "wideband / no band limit"))
        else:
            items.append(item("phone", "not_stated"))

    # ---- pitch
    if group == "pitch":
        p = t["pitch"]
        target = p.get("f0_after_praat_hz") or p.get("f0_expected_hz")
        hz, ev_s = None, None
        found = [(bool(m.group(1)), float(m.group(2)), s) for s in sents for m in PITCH_RX.finditer(s)]
        if found:
            found.sort(key=lambda x: not x[0])      # a "median pitch" value first
            _, hz, ev_s = found[0]
        if hz is None or not target:
            items.append(item("pitch", "not_stated"))
        else:
            err = abs(12 * math.log2(hz / target))
            v = "stated" if err <= PITCH_OK_ST else "contradicted" if err > PITCH_WRONG_ST else "not_stated"
            items.append(item("pitch", v, ev_s, f"{hz:g} Hz vs {target:g} Hz ({err:.2f} st)"))

    # ---- clip score: max(0, stated - contradicted - false) / true items
    true_items = [x for x in items if x["item"] not in ("invented_event", "wrong_event")]
    n_true = len({x["item"] for x in true_items})
    plus = len({x["item"] for x in true_items if x["verdict"] == "stated"})
    minus = sum(x["verdict"] == "contradicted" for x in true_items) + sum(
        x["verdict"] == "asserted" for x in items if x["item"] in ("invented_event", "wrong_event"))
    score = max(0.0, plus - minus) / n_true if n_true else 0.0
    return {"items": items, "score": score, "n_true": n_true, "stated": plus, "minus": minus,
            "claims": claims_of(text, sents, ev, t)}


def claims_of(text, sents, ev, t):
    """Category-agnostic claims for the before / after table (what the text asserts, whatever the truth)."""
    bg = {k: bool(first_pos(mentions(sents, BG_TYPE_RX[k]))) for k in BG_TYPE_RX}
    bg_sents = {m["sent"] for k in BG_TYPE_RX for m in mentions(sents, BG_TYPE_RX[k]) if m["pol"] == "pos"}
    level = [next((c for c in ("loud", "quiet", "audible") if LEVEL_RX[c].search(s)), None) for s in bg_sents]
    rv = reverb_detect(sents)[1]
    phone = bool(phone_detect(sents)[0])
    hz =[(bool(m.group(1)), float(m.group(2))) for s in sents for m in PITCH_RX.finditer(s)]
    hz.sort(key=lambda x: not x[0])
    Z = load_z()
    return {"events": sorted(c for c, ms in ev.items() if first_pos(ms)), "babble": bg["babble"], "music": bg["music"],
            "bg_audible": any(c in ("loud", "audible") for c in level),
            "reverb": bool(rv), "phone": phone, "pitch_hz": hz[0][1] if hz else None, "gender": Z.read_gender(text or ""),
            "nothing_else": bool(GENERIC_NO_EVENT.search(text or ""))}


# ------------------------------------------------------------------------------------------------- aggregation
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def boot_ci(xs, n=1000, seed=SEED):
    xs = list(xs)
    if not xs:
        return (float("nan"), float("nan"))
    r = random.Random(seed)
    ms = sorted(mean(r.choices(xs, k=len(xs))) for _ in range(n))
    return (ms[int(0.025 * n)], ms[int(0.975 * n) - 1])


def load_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def official(rows):
    """Run 0 (greedy) per clip from captions_raw.jsonl."""
    out = {}
    for r in rows:
        if r.get("k", 0) == 0:
            out[r["clip_id"]] = r
    return out


ERROR_NAME = {
    ("language", "contradicted"): "language wrong", ("language", "not_stated"): "language missing",
    ("gender", "contradicted"): "gender wrong", ("gender", "not_stated"): "gender missing",
    ("vocal_event", "not_stated"): "event missed", ("sound_event", "not_stated"): "event missed",
    ("vocal_event", "hedged"): "event hedged", ("sound_event", "hedged"): "event hedged",
    ("vocal_event", "contradicted"): "event denied (no events / nothing else happens)",
    ("sound_event", "contradicted"): "event denied (no events / nothing else happens)",
    ("noise_type", "not_stated"): "background type missed", ("noise_type", "contradicted"): "background denied",
    ("noise_type", "hedged"): "background hedged",
    ("noise_level", "not_stated"): "background level missing", ("noise_level", "contradicted"): "background level wrong",
    ("reverb", "not_stated"): "reverb missed", ("reverb", "contradicted"): "reverb denied (dry)",
    ("reverb", "hedged"): "reverb hedged",
    ("reverb_strength", "not_stated"): "reverb strength missing or wrong",
    ("reverb_strength", "contradicted"): "reverb denied (dry)",
    ("phone", "not_stated"): "phone channel missed", ("phone", "contradicted"): "phone denied (wideband)",
    ("pitch", "not_stated"): "pitch missing or 1-2 st off", ("pitch", "contradicted"): "pitch > 2 st off",
    ("phone", "mixed"): "phone said and denied (wideband)", ("reverb", "mixed"): "reverb said and denied (dry)",
    ("noise_type", "mixed"): "background said and denied",
    ("invented_event", "asserted"): "invented event", ("wrong_event", "asserted"): "wrong event category",
}


def error_name(x):
    if x["item"].endswith("_time") and x["verdict"] != "stated":
        if x["verdict"] == "contradicted":
            return "event denied (no events / nothing else happens)"
        return "event mistimed" if (x["note"] or "").startswith("placed") else (
            "event named without time" if x["note"] == "no time" else None)
    return ERROR_NAME.get((x["item"], x["verdict"]))


def table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def fmt(x, d=3):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--after", required=True, help="captions_raw.jsonl of the transformed clips")
    ap.add_argument("--before", help="captions_raw.jsonl of the original clips (optional)")
    ap.add_argument("--lid-after"); ap.add_argument("--lid-before")
    ap.add_argument("--code", help="folder with zs_common.py (default: next to this file)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load_z(a.code)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = {t["clip_id"]: t for t in load_jsonl(a.truth)}
    after = official(load_jsonl(a.after))
    before = official(load_jsonl(a.before)) if a.before and Path(a.before).is_file() else {}
    missing = sorted(set(truth) - set(after))
    assert not missing, f"{len(missing)} clip(s) of truth.jsonl have no run-0 caption, e.g. {missing[:3]}"
    ids = sorted(truth, key=lambda c: (t_order(truth[c]), c))

    res = {"final": {}, "moss": {}}
    for cid in ids:
        r = after[cid]
        res["final"][cid] = score_text(r["description"], truth[cid])
        res["moss"][cid] = score_text(r["moss_text"], truth[cid])
        moss_text = r["moss_text"]
        for x in res["final"][cid]["items"]:
            x["source"] = (None if not x["evidence"] else "moss" if x["evidence"].strip() in moss_text else "code")
    bres = {cid: score_text(before[cid]["description"], truth[cid]) for cid in ids if cid in before}

    # ---- items.jsonl, by_clip.csv
    with open(out / "items.jsonl", "w", encoding="utf-8") as fh:
        for view in ("final", "moss"):
            for cid in ids:
                for x in res[view][cid]["items"]:
                    fh.write(json.dumps({"view": view, "clip_id": cid, "group": truth[cid]["group"],
                                         "subtype": truth[cid]["subtype"], "language": truth[cid]["language"], **x},
                                        ensure_ascii=False) + "\n")
    with open(out / "by_clip.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "language", "group", "subtype", "score_final", "score_moss", "n_true", "stated_final",
                    "minus_final", "words_final"])
        for cid in ids:
            f, m = res["final"][cid], res["moss"][cid]
            w.writerow([cid, truth[cid]["language"], truth[cid]["group"], truth[cid]["subtype"], round(f["score"], 4),
                        round(m["score"], 4), f["n_true"], f["stated"], f["minus"], len(after[cid]["description"].split())])

    # ---- scores
    def agg(view, sel):
        xs = [res[view][c]["score"] for c in ids if sel(truth[c])]
        lo, hi = boot_ci(xs)
        return {"n": len(xs), "score": mean(xs), "lo": lo, "hi": hi}

    LANG = {"hindi": "hi", "tamil": "ta"}
    summ = {"overall": {v: agg(v, lambda t: True) for v in res},
            "language": {L: {v: agg(v, lambda t, L=L: t["language"] == L) for v in res} for L in LANG},
            "group": {g: {v: agg(v, lambda t, g=g: t["group"] == g) for v in res}
                      for g in dict.fromkeys(truth[c]["group"] for c in ids)},
            "subtype": {f"{g}/{s}": agg("final", lambda t, g=g, s=s: t["group"] == g and t["subtype"] == s)
                        for g, s in dict.fromkeys((truth[c]["group"], truth[c]["subtype"]) for c in ids)}}

    # items by id: verdict rates
    def item_rates(view):
        rows = collections.defaultdict(collections.Counter)
        for cid in ids:
            for x in res[view][cid]["items"]:
                rows[x["item"]][x["verdict"]] += 1
                rows[x["item"]]["n"] += 1
        out_ = []
        for iid, c in rows.items():
            n = c["n"]
            if iid in ("invented_event", "wrong_event"):
                out_.append({"item": iid, "axis": AXIS[iid], "n": n, "stated": "", "contradicted": "",
                             "asserted (false)": fmt(c["asserted"] / n), "hedged": "", "mixed": ""})
            else:
                out_.append({"item": iid, "axis": AXIS[iid], "n": n, "stated": fmt(c["stated"] / n),
                             "contradicted": fmt(c["contradicted"] / n), "asserted (false)": "",
                             "hedged": fmt(c["hedged"] / n), "mixed": fmt(c["mixed"] / n)})
        return out_
    summ["items"] = {v: item_rates(v) for v in res}

    # axis score: stated share of the axis's true items, minus contradictions + false items, per axis
    axis = collections.defaultdict(lambda: collections.Counter())
    for cid in ids:
        for x in res["final"][cid]["items"]:
            c = axis[x["axis"]]
            if x["item"] in ("invented_event", "wrong_event"):
                c["false"] += x["verdict"] == "asserted"
            else:
                c["n"] += 1; c["stated"] += x["verdict"] == "stated"; c["contra"] += x["verdict"] == "contradicted"
    summ["axis"] = {k: {"true_items": c["n"], "stated": c["stated"] / c["n"] if c["n"] else None,
                        "contradicted": c["contra"] / c["n"] if c["n"] else None, "false_asserted": c["false"]}
                    for k, c in sorted(axis.items())}

    # errors
    err = collections.Counter()
    for cid in ids:
        for x in res["final"][cid]["items"]:
            name = error_name(x) if x["verdict"] not in ("stated", "clear") else None
            if name:
                err[(name, truth[cid]["language"], truth[cid]["group"])] += 1
    with open(out / "errors.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["error", "language", "group", "clips"])
        for (name, L, g), n in sorted(err.items(), key=lambda kv: (-kv[1], kv[0])):
            w.writerow([name, L, g, n])
    by_err = collections.Counter()
    for (name, _, _), n in err.items():
        by_err[name] += n
    summ["errors"] = dict(by_err.most_common())

    # where the stated evidence came from (final view)
    src = collections.defaultdict(collections.Counter)
    for cid in ids:
        for x in res["final"][cid]["items"]:
            if x["verdict"] == "stated":
                src[x["item"]][x.get("source")] += 1
    summ["stated_source"] = {k: dict(v) for k, v in src.items()}

    # before / after
    if bres:
        ba = []
        for g in ("vocal_event", "sound_event", "noise", "room", "phone", "pitch"):
            cs = [c for c in ids if truth[c]["group"] == g and c in bres]
            if not cs:
                continue
            def claim(r, c, g=g):
                t, cl = truth[c], r["claims"]
                if g.endswith("_event"):
                    return t["events"][0]["category"] in cl["events"]
                if g == "noise":
                    return cl[t["noise"]["type"]] if t["noise"]["type"] in ("babble", "music") else cl["bg_audible"]
                return cl["reverb"] if g == "room" else cl["phone"] if g == "phone" else None
            if g == "pitch":
                errs, flips = [], 0
                for c in cs:
                    hb, ha = bres[c]["claims"]["pitch_hz"], res["final"][c]["claims"]["pitch_hz"]
                    if hb and ha:
                        errs.append(abs(12 * math.log2(ha / hb) - truth[c]["pitch"]["semitones"]))
                    flips += (bres[c]["claims"]["gender"] or "") != (res["final"][c]["claims"]["gender"] or "")
                summ["pitch_shift"] = {"clips": len(cs), "with_both_hz": len(errs),
                                       "median_abs_error_st": sorted(errs)[len(errs) // 2] if errs else None,
                                       "within_1_st": sum(e <= 1 for e in errs), "gender_changed": flips}
                continue
            cnt = collections.Counter()
            for c in cs:
                b, a_ = bool(claim(bres[c], c)), bool(claim(res["final"][c], c))
                cnt[("both" if b and a_ else "only after" if a_ else "only before" if b else "neither")] += 1
            claim_name = {"vocal_event": "the inserted category", "sound_event": "the inserted category",
                          "noise": "the added type (voices / music), or an audible background for noise",
                          "room": "reverberation",
                          "phone": "telephone / narrowband"}[g]
            ba.append({"group": g, "claim": claim_name, "clips": len(cs), **{k: cnt[k] for k in
                       ("only after", "both", "only before", "neither")}})
        summ["before_after"] = ba
        inv_b = sum(bool(bres[c]["claims"]["events"]) for c in bres)
        summ["before_invented_event_clips"] = {"clips": len(bres), "with_event_claim": inv_b}

    # LID
    for tag, p in (("after", a.lid_after), ("before", a.lid_before)):
        if p and Path(p).is_file():
            lid = {r["clip_id"]: r for r in load_jsonl(p)}
            per = collections.defaultdict(list)
            for cid in ids:
                if cid in lid:
                    per[truth[cid]["group"]].append(bool(lid[cid]["lid_ok"]))
            summ[f"lid_{tag}"] = {g: {"n": len(v), "accuracy": mean(v)} for g, v in per.items()}

    # ---- results_round0.csv (mid-term results format)
    with open(out / "results_round0.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["track", "part", "language", "system", "measure", "value", "n_items"])
        for L, code_ in LANG.items():
            s = summ["language"][L]["final"]
            if s["n"]:
                w.writerow([2, "captioner", code_, "round_0", "rubric_score", f"{s['score']:.4f}", s["n"]])

    # ---- audit.csv: 60 verdicts, stratified by item id (final view), for a human check
    r = random.Random(SEED)
    pool = collections.defaultdict(list)
    for cid in ids:
        for x in res["final"][cid]["items"]:
            pool[x["item"]].append((cid, x))
    picks = []
    keys = sorted(pool)
    while len(picks) < 60 and any(pool.values()):
        for k in keys:
            if pool[k] and len(picks) < 60:
                picks.append(pool[k].pop(r.randrange(len(pool[k]))))
    with open(out / "audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "group", "subtype", "item", "verdict", "note", "evidence", "truth", "description",
                    "human_agrees (y/n)"])
        for cid, x in picks:
            t = truth[cid]
            tt = {k: t[k] for k in ("events", "noise", "room", "channel", "pitch", "language", "gender") if t.get(k)}
            w.writerow([cid, t["group"], t["subtype"], x["item"], x["verdict"], x["note"] or "", x["evidence"] or "",
                        json.dumps(tt, ensure_ascii=False), after[cid]["description"], ""])

    # ---- summary.md / .json
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    md = ["# Round 0 (MOSS pass A) on the transform dev set: rule scorer", "",
          f"{len(ids)} clips; truth = the known change of each clip (notebook 03). Clip score = max(0, stated - "
          "contradicted - false) / true items; rubric score = mean over clips (x10 = Rime points), 95% bootstrap CI.",
          "**final** = the description as submitted (MOSS + code-written measured sentences); **moss** = MOSS's own text.",
          "", "## Overall", ""]
    rows = [{"view": v, "clips": summ["overall"][v]["n"], "rubric score": fmt(summ["overall"][v]["score"]),
             "x10": fmt(10 * summ["overall"][v]["score"], 2),
             "95% CI (x10)": f"[{fmt(10 * summ['overall'][v]['lo'], 2)}, {fmt(10 * summ['overall'][v]['hi'], 2)}]"}
            for v in res]
    md += [table(rows, ["view", "clips", "rubric score", "x10", "95% CI (x10)"]), "", "## By language and group (x10)", ""]
    rows = []
    for k, d in list(summ["language"].items()) + list(summ["group"].items()):
        rows.append({"set": k, "clips": d["final"]["n"], "final": fmt(10 * d["final"]["score"], 2),
                     "CI": f"[{fmt(10 * d['final']['lo'], 2)}, {fmt(10 * d['final']['hi'], 2)}]",
                     "moss": fmt(10 * d["moss"]["score"], 2)})
    md += [table(rows, ["set", "clips", "final", "CI", "moss"]), "", "## By subtype (final, x10)", ""]
    md += [table([{"subtype": k, "clips": d["n"], "score": fmt(10 * d["score"], 2),
                   "CI": f"[{fmt(10 * d['lo'], 2)}, {fmt(10 * d['hi'], 2)}]"} for k, d in summ["subtype"].items()],
                 ["subtype", "clips", "score", "CI"]), ""]
    for v in res:
        md += [f"## Items ({v})", "", table(summ["items"][v], ["item", "axis", "n", "stated", "contradicted",
                                                                 "asserted (false)", "hedged", "mixed"]), ""]
    md += ["## Axes (final)", "", table([{"axis": k, **{kk: (fmt(vv) if isinstance(vv, float) else vv)
                                                      for kk, vv in d.items()}} for k, d in summ["axis"].items()],
                                        ["axis", "true_items", "stated", "contradicted", "false_asserted"]), ""]
    md += ["## Errors by category (final)", "", table([{"error": k, "clips": n} for k, n in summ["errors"].items()],
                                                       ["error", "clips"]), ""]
    md += ["## Where stated items came from (final): MOSS's own sentence or a code-written measured sentence", "",
           table([{"item": k, "moss": v.get("moss", 0), "code": v.get("code", 0)} for k, v in summ["stated_source"].items()],
                 ["item", "moss", "code"]), ""]
    if "before_after" in summ:
        md += ["## Before -> after (same clip, same pipeline): does the claim follow the change?", "",
               table(summ["before_after"], ["group", "claim", "clips", "only after", "both", "only before", "neither"]),
               "", f"Original clips with an event claim (all are event-free in the golden claims): "
               f"{summ['before_invented_event_clips']['with_event_claim']}/{summ['before_invented_event_clips']['clips']}"]
        if "pitch_shift" in summ:
            p = summ["pitch_shift"]
            md += ["", f"Pitch: {p['with_both_hz']}/{p['clips']} clips state a pitch before and after; shift error median "
                   f"{fmt(p['median_abs_error_st'], 2)} st, {p['within_1_st']} within 1 st; gender word changed on "
                   f"{p['gender_changed']} clip(s)."]
        md.append("")
    for tag in ("after", "before"):
        if f"lid_{tag}" in summ:
            md += [f"## MOSS language ID ({tag})", "", table([{"group": g, "clips": d["n"], "accuracy": fmt(d["accuracy"])}
                                                            for g, d in summ[f"lid_{tag}"].items()],
                                                           ["group", "clips", "accuracy"]), ""]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    o = summ["overall"]
    print(f"rubric score (final) {o['final']['score']:.4f} = {10 * o['final']['score']:.2f}/10 "
          f"[{10 * o['final']['lo']:.2f}, {10 * o['final']['hi']:.2f}]; moss {10 * o['moss']['score']:.2f}/10; "
          f"{len(ids)} clips -> {out}")


def t_order(t):
    order = ["control", "vocal_event", "sound_event", "noise", "room", "phone", "pitch"]
    return order.index(t["group"]) if t["group"] in order else 99


if __name__ == "__main__":
    main()
