"""Round 0, improved: the measured part of the description is written by code from the golden DSP.

MOSS leaves out about a third of the facts MEASURED gives it and contradicts some (round-0 run). Here the program
writes those sentences itself, from the same dict `f` that describe_clip.facts_text renders into MEASURED (the
golden DSP: build_dataset_features.analyse_row -> describe_clip.analyse), in the wording the golden DESCRIBE_SYSTEM
asks for ("HOW TO COPY MEASURED") and the golden descriptions use. MOSS keeps what only listening can give.

    measured_sentences(f)       the measured sentences (breath groups, pauses, pitch, contour, pace, onsets,
                                quieter phrases, loudness, channel, room, noise floor, clipping)
    measured_parts(f, compact)  {"text": the same sentences, "claims": the claims of what the code wrote (raw convert
                                format with a verbatim "quote"), "code_ids": the atomic ids those claims replace}.
                                Round 29: the converter dropped facts the code had written (noise floor 19/20,
                                loudness 17/20, pitch moves 12/22 missed on the official runs), so the code writes their
                                claims itself, as the golden pipeline does for language / gender (describe_clip
                                CODE_CLAIMS); describe_clip.to_structured still checks every quote against the text.
                                Also new: phrases whose pace differs from the overall pace by >= 1 syllable a second
                                are named with their times ("slower at 2.4-3.2 s (about 4.1)"), and steady loudness
                                is "stays steady" (was "stays level"). compact=True drops the per-phrase pace list
                                (used when the description would pass 295 words; Rime cuts at 300).
    strip_measured(sentences, f) MOSS's sentences without the clauses that state a measured fact (only the facts
                                MEASURED gives: channel / room / noise floor only when f has that line), and
                                without invented microphone distances
    compose(moss_text, f, language)  MOSS's first sentence + its speaker sentence + measured_sentences(f) + the rest
                                of MOSS's text (background sounds, purpose, addressee, "Nothing else happens.").
                                A sentence that still holds a template <placeholder> is dropped (MOSS copied the
                                template in 13/100 pass-A runs of the Kaggle run); with no label sentence left, the
                                code writes "<Language>, <duration> s." from the language MOSS was given.
"""
from __future__ import annotations

import re

WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
        11: "eleven", 12: "twelve"}


def _w(n: int) -> str:
    return WORD.get(n, str(n))


def _span(a: float, b: float) -> str:
    return f"{a:.1f}–{b:.1f} s"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _semis(v: float) -> str:
    n = int(round(abs(v)))
    return f"about {_w(n)} semitone{'' if n == 1 else 's'}"


def _clean(txt: str) -> str:
    """A MEASURED channel / room / noise line as a phrase: 'X: y' -> 'X, y'; 'a or b' -> 'a' (no hedge)."""
    t = (txt or "").replace(": ", ", ")
    t = re.sub(r"\b(\w+) or \w+\b", r"\1", t)
    return t.strip().rstrip(".")


NOISE_LEVELS = (   # describe_clip.channel_room's four noise-floor levels -> (claim label, verbatim quote)
    ("digital silence", "digital silence", "digital silence"),
    ("well below the voice", "well below voice", "well below the voice"),
    ("clearly audible", "clearly audible noise", "clearly audible under the voice"),
    ("close to the voice", "close to voice", "close to the voice level"),
)
RATE_CHANGE_SYLL = 1.0       # a phrase this many syllables a second away from the overall pace is named


def measured_sentences(f: dict) -> str:
    return measured_parts(f)["text"]


def measured_parts(f: dict, compact: bool = False) -> dict:
    out, claims, code_ids = [], [], set()

    def span_of(g):
        return {"start": round(float(g["start_s"]), 2), "end": round(float(g["end_s"]), 2)}

    def move_claims(g, mv, quote):
        claims.append({"id": "pitch_rise" if mv > 0 else "pitch_fall", "label": "final rise" if mv > 0 else "final fall",
                       "value": str(int(round(abs(mv)))), "unit": "st", "quote": quote, **span_of(g)})
        claims.append({"id": "phrase_ending_type", "label": "rising ending" if mv > 0 else "falling ending",
                       "quote": quote, **span_of(g)})

    def level_claim(g, quote):
        claims.append({"id": "phrase_ending_type", "label": "level ending", "quote": quote, **span_of(g)})
    segs = [tuple(x) for x in (f.get("speech_segments_s") or [])]
    ps = [tuple(x) for x in (f.get("pauses_s") or [])]
    # breath groups and pauses ("Breath groups: their times come from the speech stretches line"; "a <length> ms pause
    # at <start>-<end> s", both from the same entry of the pauses line)
    if segs:
        n = len(segs)
        s = (f"One breath group, {_span(*segs[0])}" if n == 1 else
             f"{_w(n).capitalize()} breath groups: {', '.join(_span(a, b) for a, b in segs)}" if n <= 8 else
             f"{_w(n).capitalize()} breath groups")
        pz = [f"{int(round(1000 * (b - a)))} ms at {_span(a, b)}" for a, b in ps]
        s += (", no pauses of 200 ms or more" if not pz else
              f", with a {pz[0]} pause" if len(pz) == 1 else
              ", separated by pauses of " + _join(pz))
        out.append(s + ".")
    # pitch
    if f.get("median_pitch_hz"):
        out.append(f"Median pitch about {f['median_pitch_hz']} Hz, range about {f['pitch_range_semitones']:.1f} semitones.")
    pitched = [g for g in f.get("segments", []) if g.get("median_pitch_hz")]
    moves = [(g, g.get("final_pitch_move_semitones") or 0) for g in pitched]
    moving = [(g, mv) for g, mv in moves if abs(mv) >= 1]
    timed = 0 < len(segs) <= 8                  # the breath-group sentence gives every phrase's times
    if pitched:
        code_ids |= {"pitch_rise", "pitch_fall", "phrase_ending_type"}
    if len(pitched) == 1:
        g, mv = moves[0]
        if abs(mv) >= 1:
            q = f"ends with a {'rise' if mv > 0 else 'fall'} of {_semis(mv)} at {_span(g['start_s'], g['end_s'])}"
            out.append(f"The phrase {q}.")
            move_claims(g, mv, q)
        else:
            out.append("The contour is level at the phrase end.")
            level_claim(g, "level at the phrase end")
    elif pitched:
        if not moving:
            out.append("The contour is level across the phrases.")
            if timed:
                for g in pitched:
                    level_claim(g, "level across the phrases")
        else:
            bits = [f"the phrase at {_span(g['start_s'], g['end_s'])} ends with a {'rise' if mv > 0 else 'fall'} of {_semis(mv)}"
                    for g, mv in moving]
            for (g, mv), b in zip(moving, bits):
                move_claims(g, mv, b)
            if len(moving) < len(pitched):
                bits.append("the other phrases end level")
                if timed:
                    for g, mv in moves:
                        if abs(mv) < 1:
                            level_claim(g, "the other phrases end level")
            s = "; ".join(bits)
            out.append(s[0].upper() + s[1:] + ".")
        hi = max(pitched, key=lambda g: g["median_pitch_hz"]); lo = min(pitched, key=lambda g: g["median_pitch_hz"])
        out.append(f"Highest pitch, about {hi['median_pitch_hz']} Hz, at {_span(hi['start_s'], hi['end_s'])}; "
                   f"lowest, about {lo['median_pitch_hz']} Hz, at {_span(lo['start_s'], lo['end_s'])}.")
    # pace and onsets ("soft onset" / "abrupt onset" exactly as the phrase lines give them, with the phrase's start)
    sg = f.get("segments", [])
    s = f"About {f['syllables_per_s']:.1f} syllables a second"
    rates = [g["syllables_per_s"] for g in sg if g.get("syllables_per_s") is not None]
    overall = f.get("syllables_per_s")
    off = [g for g in sg if g.get("syllables_per_s") is not None and overall
           and abs(g["syllables_per_s"] - overall) >= RATE_CHANGE_SYLL]
    if len(rates) >= 2:
        code_ids.add("rate_change")
        if off and not compact:
            for word, pick in (("slower", lambda g: g["syllables_per_s"] < overall),
                               ("faster", lambda g: g["syllables_per_s"] > overall)):
                gs = [g for g in off if pick(g)]
                if gs:
                    qs = [f"{_span(g['start_s'], g['end_s'])} (about {g['syllables_per_s']:.1f})" for g in gs]
                    s += f", {word} at " + _join(qs)
                    for g, q in zip(gs, qs):
                        claims.append({"id": "rate_change", "label": word, "value": f"{g['syllables_per_s']:.1f}",
                                       "unit": "syll_per_s", "quote": q, **span_of(g)})
        else:
            s += f", from {min(rates):.1f} to {max(rates):.1f} per phrase"
    ons = {}
    for g in sg:
        if g.get("onset"):
            ons.setdefault(g["onset"], []).append(f"{g['start_s']:.1f}")
    for kind, ts in ons.items():
        s += f", {kind} onset{'s' if len(ts) > 1 else ''} at {_join(ts)} s"
    out.append(s + ".")
    # quieter phrases, overall loudness (no decibel numbers: the golden prompt forbids them)
    q = [g for g in sg if g.get("level_db_vs_loudest") is not None and g["level_db_vs_loudest"] < -8]
    if q:
        out.append(("The phrase at " if len(q) == 1 else "The phrases at ") + _join([_span(g["start_s"], g["end_s"]) for g in q])
                   + (" is" if len(q) == 1 else " are") + " quieter than the rest.")
    lc = f.get("loudness_change_db")
    if lc is not None:
        word = "stays steady" if abs(lc) < 3 else "rises" if lc > 0 else "falls"
        out.append(f"Overall loudness {word} from the first half to the second.")
        code_ids.add("loudness_stability")
        claims.append({"id": "loudness_stability", "quote": f"loudness {word}",
                       "label": {"stays steady": "steady loudness", "rises": "rising loudness",
                                 "falls": "falling loudness"}[word]})
    # channel, room, noise floor: from those lines, in their words
    if f.get("channel"):
        out.append(f"Channel: {_clean(f['channel'])}.")
    if f.get("room"):
        out.append(f"Room: {_clean(f['room'])}.")
    if f.get("background"):
        bg = _clean(f["background"])
        out.append(f"Noise floor: {bg}.")
        lvl = next(((lab, q) for key, lab, q in NOISE_LEVELS if key in bg and q in bg), None)
        if lvl:
            code_ids.add("noise_floor")
            claims.append({"id": "noise_floor", "label": lvl[0], "quote": lvl[1]})
    if f.get("clipped"):
        out.append("The loudest syllables are clipped.")
    return {"text": " ".join(out), "claims": claims, "code_ids": sorted(code_ids)}


# ------------------------------------------------------------------------------------------- MOSS's measured clauses
_ALWAYS = [r"\bbreath[- ]groups?\b", r"(?<!filled )\bpauses?\b", r"\bpitch", r"\bsemitones?\b", r"\bf0\b",
           r"\d\s*(?:hz|khz)\b", r"\bhz\b", r"\bsyllables?\b", r"\bpace\b", r"\btempo\b", r"\bspeaking rate\b",
           r"\bonsets?\b", r"\bloudness\b", r"\bquieter\b", r"\blouder\b", r"\bcontour\b", r"\bintonation\b",
           r"\bphrase[- ]final\b", r"\bphrase ends?\b", r"\d\s*ms\b", r"\d\s*cm\b", r"\bmicrophone\b", r"\bmic\b",
           r"\bclipp"]
_CHANNEL = [r"\bchannel\b", r"\bwide[- ]?band\b", r"\bnarrow[- ]?band\b", r"\bband[- ]?limit", r"\bbandwidth\b",
            r"\btelephone\b", r"\bcodec\b", r"\bcut[- ]?off\b"]
_ROOM = [r"\broom\b", r"\breverb", r"\becho", r"\btail\b", r"\bacoustics?\b"]
_NOISE = [r"\bnoise floor\b", r"\bbackground noise\b", r"\bnoise level\b"]
_TIME_ONLY = re.compile(r"^\s*(?:from |at |between )?\d+(?:\.\d+)?\s*[–-]\s*\d+(?:\.\d+)?\s*s\s*$")
# what only listening gives: kept from a sentence whose subject is a measured fact ("Channel and space: ..., a treated
# room, no reverberation"); anything else left there is a fragment of the measured fact ("close to the voice level")
_HEARD = re.compile(r"\b(room|reverb\w*|echo\w*|tail|hum|rumble|buzz|hiss|whistle|music|traffic|fan|birds?|dogs?|"
                    r"horns?|voices|laugh\w*|inhal\w*|exhal\w*|breath(?:y|iness|ing)?|clicks?|cough\w*|sighs?|door|"
                    r"footsteps?|wind|rain|man|woman|boy|girl|male|female|speaker|accent|teens|twenties|thirties|"
                    r"forties|fifties|sixties|seventies|modal|creak\w*|pressed|tense|nasal\w*|resonance|dark|bright|"
                    r"emphasis|stress\w*|lengthen\w*)\b", re.I)
_NATIVE = re.compile(r"[ऀ-ॿ஀-௿]")          # Devanagari / Tamil script (golden: never transcribe)
_SPEAKER = re.compile(r"\b(man|woman|boy|girl|male|female|speaker|voice)\b", re.I)
_FIRST = re.compile(r"^[^\n]{0,80}?\b[A-Z][a-z]+, \d+(?:\.\d)? s\.")       # 'Read sentence, Hindi, 5.8 s.'
PLACEHOLDER = re.compile(r"<[A-Za-z][^<>\n]{0,40}>")                       # '<gender>', '<What it is>'


def _patterns(f: dict) -> re.Pattern:
    pats = list(_ALWAYS)
    if f.get("channel"):
        pats += _CHANNEL
    if f.get("room"):
        pats += _ROOM
    if f.get("background"):
        pats += _NOISE
    return re.compile("|".join(pats), re.I)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?:(?<=[.!?])|(?<=[.!?][\"']))\s+(?=[A-Z\"'(<])", (text or "").strip()) if s.strip()]


def strip_measured(sentences: list[str], f: dict) -> list[str]:
    """Drop the clauses (split at commas / semicolons; a measured clause is split again at 'with' / 'and' / 'while')
    that state a fact MEASURED gives, and a time range left alone next to them. If the sentence's subject is a measured
    fact, only what listening gives survives from it (_HEARD). Sentences with no measured clause are kept as they are,
    except a transcription in native script (the golden prompt forbids it)."""
    rx, out = _patterns(f), []
    for s in sentences:
        if len(_NATIVE.findall(s)) >= 5:
            continue
        parts = []
        for c in re.split(r"\s*[,;]\s+", s.rstrip(".!?")):
            if rx.search(c):
                parts += [(p.strip(), bool(rx.search(p))) for p in re.split(r"\s+(?:with|and|while)\s+", c) if p.strip()]
            else:
                parts.append((c, False))
        if not any(m for _, m in parts):
            out.append(s)
            continue
        subject_measured = parts[0][1]
        keep = [c for c, m in parts if not m and not _TIME_ONLY.match(c) and re.search(r"[A-Za-z]{3}", c)
                and (not subject_measured or _HEARD.search(c))]
        if keep:
            t = ", ".join(keep).strip(" :")
            out.append(t[0].upper() + t[1:] + ".")
    return out


def compose(moss_text: str, f: dict, language: str | None = None) -> str:
    text = (moss_text or "").strip()
    m = _FIRST.match(text)
    first, rest = (m.group(0), text[m.end():]) if m else ("", text)
    if PLACEHOLDER.search(first):
        first = ""
    if not first and language and language.lower() != "unknown" and f.get("duration_s"):
        first = f"{language}, {f['duration_s']:.1f} s."
    kept = strip_measured([s for s in split_sentences(rest) if not PLACEHOLDER.search(s)], f)
    i = next((j for j, s in enumerate(kept[:2]) if _SPEAKER.search(s)), None)
    head = [first] + (kept[:i + 1] if i is not None else [])
    tail = kept[i + 1:] if i is not None else kept
    text = " ".join(x for x in head + [measured_parts(f)["text"]] + tail if x).strip()
    if len(text.split()) > 295:                 # Rime cuts at 300 words: drop the per-phrase pace list
        text = " ".join(x for x in head + [measured_parts(f, compact=True)["text"]] + tail if x).strip()
    return text
