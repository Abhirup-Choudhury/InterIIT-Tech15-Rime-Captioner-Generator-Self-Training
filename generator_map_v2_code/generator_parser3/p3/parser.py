"""The rule parser v3 (converter "cp3"): description -> raw claims, in the converter prompt's format
{"claims": [{"id", "label", "value", "unit", "start", "end"}]}, validated afterwards by generator_claims' schema.structure
(the same validator as every converter) and number-grounded by schema.grounded. No model: CPU, deterministic.

Stages:
  1 text      p3.text: one canonical spelling (units, number words, spans)
  2 timeline  p3.timeline: the clip's phrases and, per sentence, which phrase(s) each position talks about
  3 families  this module: one extractor per kind of fact. The recording side (channel, noise, room, loudness over the
              clip, pauses) is v2's (generator_claims/conv/rules.py), whose recall there is 0.71-0.99; the voice side
              (onsets, pitch per phrase, contours, phrase moves, rates) is rewritten on stage 2's phrase scoping
  4 lists     p3.lists: "varied onsets (soft, abrupt, abrupt, soft)" -> one claim per named phrase, in order
  5 conflicts two contradictory claims of one kind on one span (soft and abrupt onset; quieter and louder; rising and
              falling contour) are all dropped; exact duplicates are merged. Both are counted in parse_with_stats()

What v2 missed and v3 reads (measured on 1,500 train_25k descriptions, p3.dev):
  - every Hz value said of a phrase ("the first group (0.0-2.8 s) starts abruptly at a low 211 Hz") -> pitch_level
  - unnumbered contours of a phrase ("falling slightly at the end", "a gentle fall", "holds a level contour")
  - sized moves in any verb form ("dropping its end by about 5 semitones", "falls steeply by about 8 semitones")
  - onsets per phrase by position ("the second ... also begins abruptly", "opens softly", "takes a soft onset") and by
    distributive phrasing ("Soft onsets mark the first two phrases, shifting to abrupt starts for the latter two")
  - rates in every spelling ("6.4 syll/s"), scoped to their phrase; a phrase whose pace changes also gets a timed
    rate_change claim, the only rate claim the DSP timeline stage acts on per phrase
  - breath groups with their span ("One continuous breath group from 0.0-4.9 s"), pause counts ("nine pauses")
STRICT (nothing emitted), as v2: two sized moves for one phrase in one clause (a melodic pattern), rise-fall
compounds, decay times, "phone" as a device, pauses under 200 ms, untimed loudness or pitch levels of a part, a list
whose length does not match the phrases it names. New in v3 (found on the test-set descriptions, which have no gold):
negated moves ("no rise at the end", "none of the rises"), a move on a quoted word ("a small rise on 'aao'": the word,
not the phrase), and rising / falling contour words over a span longer than MAX_CONTOUR_S (8 s: a section, not a
phrase; level contours are kept)."""
import re

from . import lists
from .text import APPROX, COUNT_WORD, NUM, SPAN, clause_of, normalise, sentences, subclause_of
from .timeline import PAUSE_TIMED, Refs, clip_length, phrase_spans

FALL_V = r"fall|falls|falling|fell|drop|drops|dropping|dips?|dipping|declines?|declining|descends?|descending|sinks?|sinking|slides?|sliding|lowers?|lowering"
RISE_V = r"rise|rises|rising|rose|climbs?|climbing|lifts?|lifting|raises?|raising|ascends?|ascending"
CHANGE_V = r"accelerat\w*|speeds? (?:back )?up|speeding up|quicken\w*|picks? up|slows\b|slows down|slowing|slowed|decelerat\w*|faster|slower|rush\w*|drags?"
MAX_CONTOUR_S = 8.0          # a rising / falling contour word is read only for a phrase-sized span (not a 20 s section)


def _merge(spans):
    return [(min(s[0] for s in spans), max(s[1] for s in spans))] if spans and all(spans) else spans


class Parser:
    def __init__(self, description: str):
        self.text = normalise(description)
        self.claims: list[dict] = []
        self.stats = {"conflicts_dropped": 0, "duplicates_merged": 0, "lists_used": 0, "lists_skipped": 0}

    def add(self, aid, label, value=None, unit=None, span=None):
        c = {"id": aid, "label": label}
        if value is not None:
            c["value"], c["unit"] = str(value), unit
        if span:
            c["start"], c["end"] = float(span[0]), float(span[1])
        self.claims.append(c)

    # ------------------------------------------------------------------------------------------ orchestration
    def parse(self) -> dict:
        low = self.text.lower()
        self.clip = clip_length(low)
        self.groups = phrase_spans(low, self.clip)
        self.last = [None]
        self.global_claims(low)
        for line in self.text.split("\n"):
            if not line.strip():
                continue
            ls, section = self.line_span(line), None
            for _, s in sentences(line):
                own = ls or self.lead_span(s)
                if own and not ls:
                    section = own
                self.sentence_claims(s.lower(), own, None if own else section)
        self.resolve()
        return {"claims": self.claims}

    @staticmethod
    def line_span(line: str):
        m = re.match(rf"\s*{SPAN}\s*[,:]", line, re.I)
        return (float(m.group(1)), float(m.group(2))) if m else None

    @staticmethod
    def lead_span(s: str):
        m = re.match(rf"\s*(?:from|between|in|during|over|across|at)?\s*{SPAN}\s*[,:]", s, re.I)
        return (float(m.group(1)), float(m.group(2))) if m else None

    # ------------------------------------------------------------------------------------------ recording side (v2)
    def global_claims(self, t: str):
        for m in re.finditer(PAUSE_TIMED, t):
            v, a, b = [x for x in m.groups() if x is not None]
            u = "ms" if m.group(1) else "s"
            if float(v) * (1 if u == "ms" else 1000) < 200:
                continue
            span = (a, b)
            self.add("pause_duration", "pause", v, u, span)
            self.add("pause_location", "pause", span=span)
        have = {(c.get("start"), c.get("end")) for c in self.claims if c["id"] == "pause_duration"}
        for sent in re.split(r"(?<=[^\d\s])[.!?]\s+", t):
            if not re.search(r"\b(?:pauses?|silences?|gaps?|breaks?)\b", sent):
                continue
            for m in re.finditer(rf"\b{NUM}\s*(ms|s)\s+\(?\s*(?:at|from|between)\s+{SPAN}", sent):
                v, u, span = m.group(1), m.group(2), (float(m.group(3)), float(m.group(4)))
                if span in have or float(v) * (1 if u == "ms" else 1000) < 200:
                    continue
                have.add(span)
                self.add("pause_duration", "pause", v, u, span)
                self.add("pause_location", "pause", span=span)
        timed_after = rf"[^.;]{{0,40}}?\b(?:at|from|between)\s+{SPAN}"
        for m in re.finditer(rf"\b(?:pauses?|silences?|gaps?|breaks?)\s+(?:of\s+)?{APPROX}{NUM}\s*(ms|s)\b"
                             rf"|\b{NUM}\s*(ms|s)\s+(?:pause|silence|gap|break)\b", t):
            v, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            if re.match(timed_after, t[m.end(): m.end() + 60]) or re.match(r"\s*\(?\s*at\s+" + SPAN, t[m.end(): m.end() + 30]):
                continue
            if float(v) * (1 if u == "ms" else 1000) < 200:
                continue
            self.add("pause_duration", "pause", v, u)
        if re.search(r"\bno (?:internal )?(?:pauses?|silences?)\b[^.;]{0,40}\b200\s*ms\b|\bwithout (?:any )?pauses?\b|\bno pauses?\b", t):
            self.add("pause_presence", "no pauses of 200 ms or more")
        elif m := re.search(r"\b(\d+) (?:distinct |separate |short |brief |internal )?pauses\b", t):
            self.add("pause_presence", f"{COUNT_WORD.get(m.group(1), m.group(1))} pauses", m.group(1), "count")
        if m := re.search(r"\b(\d+)\s+(?:continuous\s+|separate\s+|distinct\s+|main\s+)?breath\s+groups?\b", t):
            n = m.group(1)
            sp = re.match(rf"[^.;]{{0,25}}?\b(?:from|over|spanning|across|,)?\s*{SPAN}", t[m.end(): m.end() + 50]) if n == "1" else None
            self.add("breath_group", f"{COUNT_WORD.get(n, n)} group{'' if n == '1' else 's'}", n, "count",
                     (sp.group(1), sp.group(2)) if sp else None)
        if m := re.search(rf"\bmedian (?:pitch|f0)\b[^.;\d]{{0,25}}?{APPROX}{NUM}\s*hz\b", t):
            self.add("median_f0", "median pitch", m.group(1), "Hz")
        if re.search(r"\bloudness\b[^.;]{0,60}\b(no change|unchanged|constant|consistent|steady|stable|even|uniform|level|flat)\b"
                     r"|\bno (?:significant |marked |noticeable )?(?:dynamic|loudness|volume) (?:shifts?|changes?|variation)\b"
                     r"|\b(?:constant|consistent|steady|even|stable|uniform|level) (?:loudness|volume)\b"
                     r"|\bvolume\b[^.;]{0,40}\b(?:constant|consistent|steady|stable|even|uniform|level)\b", t):
            self.add("loudness_stability", "constant")
        elif m := re.search(r"\b(?:loudness|volume|level)\b[^.;]{0,40}\b(drops?|falls?|decreases?|fades?|rises?|increases?|grows?)\b", t):
            down = m.group(1).startswith(("drop", "fall", "decreas", "fade"))
            self.add("loudness_stability", "loudness drop" if down else "loudness rise")
        if re.search(r"\bnarrowband telephone|\btelephone[- ]like\b|\btelephone (?:line|call|channel|band)\b|\bphone line\b", t):
            self.add("phone_channel", "narrowband telephone")
        if m := re.search(rf"\bcut[- ]?off\b[^.;\d]{{0,30}}?{APPROX}{NUM}\s*khz\b|\b(?:cut|band|energy|edge)[^.;\d]{{0,30}}?"
                          rf"\b(?:up to|near|at|around|above|of)\s*{APPROX}{NUM}\s*khz\b", t):
            self.add("bandwidth_cutoff", "sharp cutoff", m.group(1) or m.group(2), "kHz")
        if re.search(r"\bno band[- ]limit|\bwideband\b|\bfull[- ]band\b|\bno sharp cut[- ]?off\b", t):
            self.add("bandwidth_limitation", "no band limit")
        elif re.search(r"\bband[- ]limited\b|\blow bitrate\b|\bnarrowband\b", t):
            self.add("bandwidth_limitation", "band-limited")
        if re.search(r"\bmuffled\b", t):
            self.add("muffling", "muffled")
        if re.search(r"\bclipp(?:ing|ed)\b", t) and not re.search(r"\b(?:no|without)\b[^.;]{0,15}\bclipp", t):
            self.add("clipping", "clipping")
        self.background(t)
        self.room(t)

    def background(self, t: str):
        if re.search(r"\bdigital silence\b", t):
            self.add("noise_floor", "digital silence")
            return
        for s in re.split(r"[.;]\s+", t):
            if not re.search(r"\bnoise\b|\bhum\b|\bhiss|\brumble\b|\bmurmur|\bcrowd\b|\bchatter|\bbabble\b|\btraffic\b", s):
                continue
            if re.search(r"\bno (?:background|noise|hum|hiss)\b|\bwithout (?:any )?(?:background|noise)\b", s):
                continue
            kind = ("low hum or rumble" if re.search(r"\bhum\b|\brumble\b", s) else
                    "broadband hiss" if re.search(r"\bhiss", s) else
                    "mixed background noise" if re.search(r"\bmixed\b|\bmurmur|\bcrowd\b|\bchatter|\bbabble\b|\btraffic\b", s)
                    else None)
            level = ("close to the voice level" if re.search(r"\bclose to (?:the )?voice", s) else
                     "well below the voice" if re.search(r"\bwell below\b|\bfaint\b|\bbelow the voice\b", s) else
                     "clearly audible" if re.search(r"\baudible\b", s) and not re.search(r"\bno audible\b", s) else None)
            db = re.search(rf"{NUM}\s*db\s+below\s+(?:the|his|her|their)?\s*voice", s)
            if not (kind or level or db):
                continue
            self.add("noise_floor", " ".join(x for x in (kind, level) if x) or "background noise",
                     db.group(1) if db else None, "dB" if db else None)
            if kind == "low hum or rumble":
                self.add("steady_background_sound", "low hum or rumble")
            elif kind == "broadband hiss":
                self.add("steady_background_sound", "persistent hiss")
            return

    def room(self, t: str):
        if re.search(r"\b(?:no|without any|without|with no)\s+(?:clear |audible |noticeable |real |obvious )?(?:room )?"
                     r"(?:tail|reverb\w*|echo)\b|\bdry (?:acoustic|room|space|environment|recording|studio)\b|\banechoic\b"
                     r"|\broom is dry\b|\bstops cleanly\b", t):
            self.add("reverberation_presence", "no reverberation")
        elif re.search(r"\bsmall (?:room|space|enclosed|indoor)\b|\bshort (?:reverberation |room |reverb )?tail\b", t):
            self.add("room_size", "small room")
        elif re.search(r"\b(?:noticeable|audible|clearly audible|clear|strong|long|heavy|bright|lots of|a lot of|plenty of)\b"
                       r"[^.;]{0,25}?\b(?:reverberation|reverb|echo)\b|\breverberant\b|\blingers?\b|\blarge (?:room|hall|space)\b"
                       r"|\bhall\b|\brings? for\b|\bacoustically live\b", t):
            self.add("reverberation_presence", "audible reverberation")

    # ------------------------------------------------------------------------------------------ voice side (v3)
    def sentence_claims(self, t: str, lead, section):
        R = Refs(t, self.groups, self.last)

        def scopes(pos, merge=False):
            if lead:
                return [lead]
            sp = R.scope_at(pos)
            if sp:
                if len(sp) >= 2 and len(sp) == len(self.groups) and all(a == b for a, b in zip(sp, self.groups)):
                    return [None]                                    # "both phrases", "all phrases": the whole clip
                return _merge(sp) if merge else sp
            return [section] if section else [None]

        taken = []

        def free(a, b):
            return not any(a < y and x < b for x, y in taken)

        in_list = lists.list_ranges(t)

        def negated(pos):                                            # "no rise at the end", "without a fall", "none of the rises"
            return bool(re.search(r"\b(?:no|not|without|none of the|never|nor|hardly|lacks?|lacking|instead of|rather than)\b"
                                  r"(?:\s+[a-z'-]+){0,3}\s*$", t[max(0, pos - 40): pos]))

        def on_quoted_word(pos):                                     # "a small rise on 'aao'": a word, not the phrase
            a, b = subclause_of(t, pos)
            return bool(re.search(r"\b(?:on|of|at)\s+(?:the\s+word\s+)?'[^']{1,40}'", t[pos: b]))

        def listed(pos):
            return any(a <= pos < b for a, b in in_list)

        # timed silence of a section: "8.8-9.3 s: silence."
        if lead and re.match(rf"\s*(?:from\s+)?{SPAN}\s*[:,]?\s*(?:a |an )?(?:short |brief |long |complete |total )?"
                             rf"(?:pause|silence|gap)\b", t):
            self.add("pause_location", "pause", span=lead)
        # distributive lists: "varied onsets (soft, abrupt, abrupt, soft)"
        for kind, items, pos in lists.find(t):
            sp = scopes(pos)
            if len(sp) != len(items) or None in sp:
                self.stats["lists_skipped"] += 1
                continue
            self.stats["lists_used"] += 1
            for it, s0 in zip(items, sp):
                self.emit_list_item(kind, it, s0)
        # phrase ends: "a phrase end falling about 6 semitones", "level endings", "a falling phrase end"
        for m in re.finditer(rf"\bphrase[- ]end(?:ing)?s?\b[^.;\d]{{0,14}}?\b(falling|falls|fall|rising|rises|rise|level|flat|drops?|dropping)\b"
                             rf"(?:[^.;\d]{{0,15}}?{APPROX}{NUM}\s*semitones?)?"
                             rf"|\b(level|flat|falling|rising)\s+(?:phrase[- ])?endings?\b", t):
            w = m.group(1) or m.group(3)
            d = "falling" if w.startswith(("fall", "drop")) else "rising" if w.startswith("ris") else "level"
            num = m.group(2) if d != "level" else None
            for sp in scopes(m.start()):
                self.add("phrase_ending_type", f"{d} phrase end", num, "st" if num else None, sp)
            taken.append((m.start(), m.end()))
        # sized moves: "a fall of approximately 4 semitones", "dropping its end by about 5 semitones"
        moves = []
        for m in re.finditer(rf"\b({FALL_V}|{RISE_V})\b(?:\s+[a-z']+){{0,3}}?\s+(?:of\s+|by\s+)?{APPROX}{NUM}\s*semitones?"
                             rf"|\b(?:a|an)\s+{NUM}[- ]semitones?\s+(fall|drop|rise|climb)\b", t):
            if not free(m.start(), m.end()) or listed(m.start()) or negated(m.start()):
                continue
            w0 = m.group(1) or m.group(4)
            ws = m.start(1) if m.group(1) else m.start(4)
            if t[max(0, ws - 1): ws] == "-" or t[ws + len(w0): ws + len(w0) + 1] == "-":
                continue                                             # "rise-fall contours of about 8 semitones"
            if re.search(r"\b(?:range|span|spread|within|compass|interval)\b", t[max(0, m.start() - 25): m.start()]):
                continue
            if re.search(r"\b(?:range|span|spread|compass)\b", t[m.start(): m.end()]):
                continue
            moves.append(m)
        per_clause = {}                                              # strict: two sized moves of ONE phrase in one
        for m in moves:                                              # clause are a melodic pattern -> none of them
            sc = tuple(scopes(m.start()))
            per_clause.setdefault((clause_of(t, m.start()), sc), []).append(m)
        for (_, sc), ms in per_clause.items():
            if len(ms) > 1:
                continue
            m = ms[0]
            w = m.group(1) or m.group(4)
            num = m.group(2) or m.group(3)
            rise = bool(re.fullmatch(RISE_V + "|climb", w))
            for sp in sc:
                self.add("pitch_rise" if rise else "pitch_fall", "rise" if rise else "fall", num, "st", sp)
            taken.append((m.start(), m.end()))
        moved_clauses = {subclause_of(t, m.start()) for m in moves}
        # bare phrase-final moves: "ends in a low fall", "a big rise at the end" (v2)
        for m in re.finditer(r"\bend(?:s|ing)?\s+(?:in|on|with)\s+(?:a|an)\s+(?:[a-z]+\s+){0,2}?(fall|rise|drop)\b"
                             r"|\b(?:a|an)\s+(?:[a-z]+\s+){0,2}?(rise|fall)\s+at\s+the\s+end\b"
                             r"|\b(rising|falling)\s+(?:at the end|terminal|ending)\b", t):
            w = next(g for g in m.groups() if g)
            if not free(m.start(), m.end()) or subclause_of(t, m.start()) in moved_clauses or listed(m.start()) \
                    or negated(m.start()):
                continue
            d = "rise" if w.startswith("ris") else "fall"
            for sp in scopes(m.start()):
                self.add("pitch_rise" if d == "rise" else "pitch_fall", d, span=sp)
            taken.append((m.start(), m.end()))
        # contours without a size: "falling slightly at the end", "a gentle fall", "holds a level contour", "level close"
        for m in re.finditer(r"\b(?:holds?|holding|keeps?|stays?|remains?|is|sits?|with|on|a|an)?\s*(?:a\s+)?(?:largely |mostly |relatively |fairly |generally )?"
                             r"(level|flat)\b(?:\s+(?:end\s+|final\s+|overall\s+)?(?:contour|close|delivery|intonation|pitch|line|throughout|melody))"
                             r"|\b(?:stays?|remains?|holds?|keeps?|staying|remaining|holding|stayed|remained)\s+(?:largely |mostly |fairly |relatively |essentially |almost )?(level|flat)\b"
                             r"|\bcontours?\s+(?:stays|remains|is)?\s*(?:largely |relatively |generally |mostly )?(level|flat)\b"
                             r"|\bmonotone\b|\b(?:almost |held )?(?:on|at) one pitch\b"
                             rf"|\b({FALL_V}|{RISE_V})\b(?:\s+(?:slightly|gently|gradually|marginally|steadily|softly|steeply|sharply|a little|a bit))?"
                             r"(?:\s+(?:at|towards?|by|near)\s+(?:the|its)\s+end)?"
                             r"|\b(?:a|an)\s+(?:gentle|slight|soft|small|gradual|steady|slow|steep|sharp|clear|final|marked|terminal)\s+(fall|rise|drop|decline|dip)\b", t):
            if not free(m.start(), m.end()) or listed(m.start()) or negated(m.start()):
                continue
            wm = next((i for i in range(1, (m.lastindex or 0) + 1) if m.group(i)), None)
            if wm and (t[max(0, m.start(wm) - 1): m.start(wm)] == "-" or t[m.end(wm): m.end(wm) + 1] == "-"):
                continue                                             # rise-fall compounds
            if wm and m.group(wm) not in ("level", "flat") and on_quoted_word(m.start()):
                continue                                             # a word's pitch move, not the phrase's contour
            ctx = t[max(0, m.start() - 30): m.end() + 30]
            if re.search(r"\bloud|quiet|volume|energy|intensity|tempo|pace|rate\b|syllables|\bnoise\b|\bdb\b", ctx) and not re.search(r"pitch|contour|intonation|hz\b|semitone", ctx):
                continue                                             # a loudness / pace change, not pitch
            if re.search(r"\d+(?:\.\d+)?\s*(?:hz|semitones?)", t[m.end(): m.end() + 30]):
                continue                                             # "rising to 217 Hz": a level, read below
            sc = subclause_of(t, m.start())
            if sc in moved_clauses:
                continue
            w = next((g for g in m.groups() if g), "level")
            d = "level" if w in ("level", "flat") or "monotone" in m.group(0) or "one pitch" in m.group(0) else \
                ("rising" if re.fullmatch(RISE_V, w) else "falling")
            if not lead and not R.scope_at(m.start()) and not section and d != "level":
                continue                                             # untimed fall / rise words are too loose to read
            if "-" in t[max(0, m.start() - 1): m.end() + 1]:
                continue                                             # rise-fall compounds
            for sp in scopes(m.start()):
                if d != "level" and sp and float(sp[1]) - float(sp[0]) > MAX_CONTOUR_S:
                    continue
                self.add("pitch_contour", f"{d} contour", span=sp)
            taken.append((m.start(), m.end()))
        # range: "range about 8.3 semitones", "a narrow span of just 1.8 semitones", "within about 5 semitones"
        for m in re.finditer(rf"\b(?:range|span|spread|compass)\b[^.;\d]{{0,40}}?{APPROX}{NUM}\s*semitones?"
                             rf"|\bwithin\s+{APPROX}{NUM}\s*semitones?", t):
            ctx = t[max(0, m.start() - 20): m.end()]
            label = "narrow range" if "narrow" in ctx else ("wide range" if "wid" in ctx else "range")
            sp = scopes(m.start(), merge=True) if (lead or R.scope_at(m.start()) or section) else [None]
            for s0 in sp:
                self.add("pitch_range", label, m.group(1) or m.group(2), "st", s0)
        if m := re.search(r"\b(?:over|across|spanning|of|within)\s+(?:about|around|roughly|nearly|almost)?\s*(?:an|one)\s+octave\b", t):
            self.add("pitch_range", "range", "12", "st", scopes(m.start(), merge=True)[0])
        # speaking rate (+ a timed rate_change where a phrase's pace changes)
        for m in re.finditer(rf"{NUM}\s*syllables per second", t):
            sc0 = scopes(m.start(), merge=True)
            timed = sc0 != [None]
            for s0 in sc0:
                self.add("speaking_rate", "rate" if timed else "average pace", m.group(1), "syll_per_s", s0)
                a, b = subclause_of(t, m.start())
                if timed and re.search(rf"\b(?:{CHANGE_V})", t[a:b]):
                    self.add("rate_change", "pace change", m.group(1), "syll_per_s", s0)
        # onsets, each mention scoped by its own position; "abrupt onsets at 0.02 s and 3.97 s" -> points
        for m in re.finditer(r"\b(soft|gentle|gradual|smooth|abrupt|sharp|hard|clean)\s+(?:onsets?|starts?|entr(?:y|ies)|attacks?)\b"
                             r"|\b(?:begins?|starts?(?: off)?|opens?|launch\w*|enters?|comes? in|kicks? off|beginning|starting|opening|snaps? (?:on|in)|initiates?|breaks? in|cuts? in|eases? in|sets? off|starts? up|resumes?|returns?|re-?enters?)\s+(?:\w+\s+)?(abruptly|softly|gently|gradually|smoothly|sharply|suddenly)\b"
                             r"|\b(abrupt)(?:ly)?\s+(?:return|re-?entry|beginning)s?\b"
                             r"|\b(?:takes|with|has|uses)\s+(?:a|an)\s+(soft|abrupt|gentle|sharp|gradual)\s+(?:onset|start|entry)\b"
                             r"|\bonsets?\s+(?:are|is|stay|remain|being)\s+(?:all\s+|mostly\s+|uniformly\s+)?(abrupt|soft|gentle|sharp|gradual)\b", t):
            if listed(m.start()):
                continue
            w = next(g for g in m.groups() if g)
            kind = "abrupt" if w.startswith(("abrupt", "sharp", "hard", "sudden", "clean")) else "soft"
            pts = re.match(rf"\s*at\s+{NUM}\s*s\b((?:\s*(?:,|and|,\s*and)\s*{NUM}\s*s\b)*)", t[m.end(): m.end() + 60])
            if pts:
                for x in [pts.group(1)] + re.findall(rf"{NUM}\s*s\b", pts.group(2) or ""):
                    self.add("onset_type", f"{kind} onset", span=(x, x))
                continue
            for sp in scopes(m.start()):
                self.add("onset_type", f"{kind} onset", span=sp)
        # loudness of a part (untimed levels cannot be checked: skipped)
        for m in re.finditer(r"\bquieter\b|\bsofter than\b|\bquiet (?:start|stretch|phrase|opening|ending|group)\b|\blower (?:volume|level)\b"
                             r"|\bless loud\b|\bmore softly\b|\bmuch softer\b|\bbegins quietly\b|\bstarts quietly\b|\bdrops? in volume\b"
                             r"|\b(louder|more forceful|more emphatic|stronger|raised volume|higher volume|projects? more)\b", t):
            loud = bool(m.group(1))
            sc = scopes(m.start())                                   # one claim per named phrase
            if sc == [None]:
                continue
            if section and not lead and not R.scope_at(m.start()) and "'" in t[:m.start()]:
                continue                                             # describes a quoted word, not the section
            for s0 in sc:
                self.add("loudness_level", "louder" if loud else "quieter", span=s0)
        # pitch levels of a part: "at a low 211 Hz", "climbs to 238 Hz", "the clip's highest average pitch of 269 Hz"
        for m in re.finditer(rf"{NUM}\s*hz\b", t):
            pre = t[max(0, m.start() - 40): m.start()]
            post = t[m.end(): m.end() + 8]
            if re.search(r"(?:from|between)\s+\d+(?:\.\d+)?\s*(?:hz\s*)?(?:to|and|-)\s*$|\d\s*(?:hz\s*)?(?:to|-)\s*$", pre) or \
                    re.match(r"\s*(?:to|-|and)\s*\d", post):
                continue                                             # a range "from 203 to 287 Hz"
            if re.search(r"resonan|ring|colou?r|noise|formant|tone at|hum|buzz|whine|cut|band|khz", pre[-25:]):
                continue
            med = "median" in pre[-30:]
            timed = lead or R.scope_at(m.start()) or section
            if med and not (lead or R.scope_at(m.start())):
                continue                                             # the clip's median: read globally
            if not timed:
                continue
            lab = ("lowest pitch" if "lowest" in pre else "highest pitch" if re.search(r"highest|peak", pre) else "pitch level")
            for s0 in scopes(m.start(), merge=True):
                if s0 is None:
                    continue
                self.add("median_f0" if med else "pitch_level", "median pitch" if med else lab, m.group(1), "Hz", s0)

    def emit_list_item(self, kind: str, item: str, span):
        if kind == "onset":
            k = "abrupt" if re.search(r"abrupt|sharp|hard|sudden", item) else "soft" if re.search(r"soft|gentle|gradual|smooth", item) else None
            if k:
                self.add("onset_type", f"{k} onset", span=span)
        elif kind == "contour":
            num = re.search(rf"{NUM}\s*(?:semitones?)?", item)
            if re.search(r"level|flat", item):
                self.add("pitch_contour", "level contour", span=span)
            elif re.search(RISE_V, item):
                self.add("pitch_rise", "rise", num.group(1) if num else None, "st" if num else None, span) if num else \
                    self.add("pitch_contour", "rising contour", span=span)
            elif re.search(FALL_V, item):
                self.add("pitch_fall", "fall", num.group(1) if num else None, "st" if num else None, span) if num else \
                    self.add("pitch_contour", "falling contour", span=span)
        elif kind == "ending":
            d = "level" if re.search(r"level|flat", item) else "rising" if re.search(RISE_V, item) else \
                "falling" if re.search(FALL_V, item) else None
            if d:
                self.add("phrase_ending_type", f"{d} phrase end", span=span)

    # ------------------------------------------------------------------------------------------ conflicts
    def resolve(self):
        def key(c):
            return (c["id"], c.get("start"), c.get("end"))
        kind = {"onset_type": lambda c: "abrupt" in c["label"], "loudness_level": lambda c: c["label"] == "louder",
                "pitch_contour": lambda c: c["label"].split()[0]}
        groups = {}
        for c in self.claims:
            if c["id"] in kind:
                groups.setdefault(key(c), set()).add(kind[c["id"]](c))
        out, seen = [], set()
        for c in self.claims:
            if c["id"] in kind and len(groups.get(key(c), ())) > 1:
                self.stats["conflicts_dropped"] += 1
                continue
            sig = (c["id"], c["label"], c.get("value"), c.get("unit"), c.get("start"), c.get("end"))
            if sig in seen:
                self.stats["duplicates_merged"] += 1
                continue
            seen.add(sig)
            out.append(c)
        self.claims = out


def parse(description: str) -> dict:
    """description -> raw claims {"claims": [...]} in the converter prompt's format."""
    return Parser(description).parse()


def parse_with_stats(description: str) -> tuple[dict, dict]:
    p = Parser(description)
    return p.parse(), p.stats
