"""The rule-based converter (CPU, no model): regular expressions for the claims the DSP renderer can act on, written
in the converter prompt's raw format and validated by the same code as the LLM converters (schema.structure).

Two description styles are read: our captioner's ("pauses of 380 ms at 3.0-3.4 s", "0.0-2.1 s, ... Soft onset.
Highest pitch of the clip, about 247 Hz, with a phrase end falling about 6 semitones. Rate 5.3 syllables/s.") and the
free prose of the test-set descriptions we sent to Rime ("0.0-1.4 s: 'suno, idhar aao' ... with a small rise on
'aao'.", "a pause of about 300 ms", "within about five semitones", "a soft, steady hiss about 15 dB below the voice").

LENIENT where a reading is safe: many phrasings per fact, number words ("five semitones", "an octave" = 12),
sections written inline ("0-5 s, humming. He hums ... around 130 Hz ...": the span carries over to the next sentences
until the next span), untimed pauses ("pauses of about 400 ms between sentences"), timed silences ("8.8-9.3 s:
silence."), rises / falls without a number ("ends in a low fall", "a big rise at the end").
STRICT where a reading is risky (nothing is emitted):
  - two pitch moves in one clause ("a rise of about five semitones ..., then a quick drop of about seven"): a melodic
    pattern, not a phrase ending; rise-fall compounds likewise
  - a decay time ("decay of about 1 s"): the scorer's decay is per 20 dB, a different quantity; only the room class
  - "phone" as a recording device is not a telephone channel; "room colour" is not reverberation; "no background" is
    not a noise claim (the renderer cannot remove noise, and the level it implies is unknown)
  - pauses shorter than 200 ms (the scorer's shortest pause), "held for N ms", syllable lengths, pulses
  - loudness and pitch-level claims without a time; a louder / quieter word that sits after a quoted word ('...')
    in a sentence that only inherits its section (it describes that word, not the section)
Numbers stay as written; schema.grounded later removes any claim whose number is not in the description.

Time scope of a claim, in this order: an explicit span in its own phrase ("380 ms at 3.0-3.4 s"); the span that
starts its line or its sentence; the phrases its clause names by order ("the first phrase", "both phrases", with the
breath-group spans); the nearest span at most 60 characters before it (not one of a pause / pitch-level phrase); the
section it sits in (a span that started an earlier sentence of the same paragraph). Otherwise untimed."""
import re

NUM = r"(\d+(?:\.\d+)?)"
SPAN = rf"{NUM}\s*(?:-|to|and)\s*{NUM}\s*(?:s|sec|secs|seconds?)\b"
APPROX = r"(?:about|around|roughly|approximately|near|nearly|close to|some|almost|~)?\s*"
WORDNUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
           "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15", "twenty": "20", "a single": "1",
           "single": "1", "half a": "0.5", "half": "0.5"}
COUNT_WORD = {v: k for k, v in WORDNUM.items() if " " not in k and k not in ("single", "half")}
UNIT_AHEAD = r"(?:continuous\s+)?(?:semitones?|breath\s+groups?|pauses?|groups?|seconds?|syllables?|db|decibels?|ms|milliseconds?|hz)"


def normalise(text: str) -> str:
    t = re.sub(r"[‐-―−]", "-", text)          # every dash -> "-"
    t = t.replace(" ", " ").replace("’", "'").replace("‘", "'")
    words = "|".join(sorted(map(re.escape, WORDNUM), key=len, reverse=True))
    t = re.sub(rf"\b({words})\b(?=\s+{UNIT_AHEAD}\b)", lambda m: WORDNUM[m.group(1).lower()], t, flags=re.I)
    return t


def sentences(line: str) -> list[tuple[int, str]]:
    """(offset, sentence) pieces of a line; splits at '. ' / '! ' / '? ' (decimals like 5.8 have no space after the
    dot; ';' does not split, so "From 0.1-3.0 s, ...; the pitch rises ..." keeps its time)."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[^\d\s])[.!?]\s+|(?<=\d)\.\s+(?=[A-Z0-9])", line):
        out.append((start, line[start:m.start() + 1]))
        start = m.end()
    if start < len(line):
        out.append((start, line[start:]))
    return out


def clause_of(t: str, pos: int) -> tuple[int, int]:
    a = t.rfind(";", 0, pos) + 1
    b = t.find(";", pos)
    return a, (b if b >= 0 else len(t))


class Parser:
    def __init__(self, description: str):
        self.text = normalise(description)
        self.claims: list[dict] = []

    def add(self, aid, label, value=None, unit=None, span=None):
        c = {"id": aid, "label": label}
        if value is not None:
            c["value"], c["unit"] = str(value), unit
        if span:
            c["start"], c["end"] = float(span[0]), float(span[1])
        self.claims.append(c)

    # ---------------------------------------------------------------- scope
    @staticmethod
    def line_span(line: str):
        """The segment-line format: the line starts with a bare span and a comma ("0.0-2.1 s, initial offer. ...")."""
        m = re.match(rf"\s*{SPAN}\s*,", line, re.I)
        return (m.group(1), m.group(2)) if m else None

    @staticmethod
    def lead_span(s: str):
        m = re.match(rf"\s*(?:from|between|in|during|over|across)?\s*{SPAN}", s, re.I)
        return (m.group(1), m.group(2)) if m else None

    @staticmethod
    def near_span(s: str, pos: int):
        best = None
        for m in re.finditer(SPAN, s[:pos], re.I):
            before = s[max(0, m.start() - 12): m.start()].lower()
            if re.search(r"(ms|hz)\s*(at|from|between|in)?\s*$", before) or re.search(r"\bat\s*$", before):
                continue                                     # part of a pause / pitch-level phrase
            if pos - m.end() <= 60:
                best = (m.group(1), m.group(2))
        return best

    def group_spans(self, t: str) -> list[tuple[str, str]]:
        """The phrases in order: the spans listed with the breath groups ("Two breath groups, 0.0-1.5 s and 1.9-5.3 s"),
        else derived from the listed timed pauses and the clip length of the first sentence."""
        for sent in re.split(r"(?<=[^\d\s])[.!?]\s+", t):
            if "breath group" not in sent:
                continue
            spans = []
            for m in re.finditer(SPAN, sent):
                before = sent[max(0, m.start() - 12): m.start()]
                if re.search(r"(ms\s*)?\bat\s*$|ms\s*(from|between)\s*$", before):
                    continue
                spans.append((m.group(1), m.group(2)))
            if len(spans) >= 2:
                return spans
        pauses = [(float(m.group(2)), float(m.group(3))) for m in
                  re.finditer(rf"\b(\d+)\s*ms\b[^.;]{{0,40}}?\b(?:at|from|between)\s+{SPAN}", t)]
        dur = re.match(r"[^.]*?(\d+(?:\.\d+)?)\s*s\.", t)
        if not pauses or not dur:
            return []
        edges = [0.0] + [x for p in sorted(pauses) for x in p] + [float(dur.group(1))]
        return [(f"{edges[i]:g}", f"{edges[i + 1]:g}") for i in range(0, len(edges) - 1, 2) if edges[i + 1] > edges[i]]

    ORD = {"first": 0, "opening": 0, "initial": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5,
           "final": -1, "last": -1, "closing": -1}

    def ordinal_spans(self, clause: str) -> list | None:
        """Phrases a clause refers to by order ("the first phrase", "the second", "both phrases", "the first three
        phrases", "the final phrase"), as spans; None when it names none (or the phrases are not known)."""
        g = self.groups
        if len(g) < 2:
            return None
        if re.search(r"\b(?:both|all(?: \d+| two| three| four| five| six| seven| eight)?) (?:phrases|groups|breath groups)\b", clause):
            return list(g)
        if m := re.search(r"\bfirst (\d+|two|three|four|five|six) (?:phrases|groups|breath groups)\b", clause):
            n = int(WORDNUM.get(m.group(1), m.group(1)))
            return list(g[:n]) if n <= len(g) else None
        if m := re.search(r"\bthe (first|opening|initial|second|third|fourth|fifth|sixth|final|last|closing)\b(?! half)"
                          r"(?:\s+(?:phrase|group|breath group|stretch|segment|part))?", clause):
            i = self.ORD[m.group(1)]
            return [g[i]] if -len(g) <= i < len(g) else None
        return None

    # ---------------------------------------------------------------- claims
    def parse(self) -> dict:
        low_all = self.text.lower()
        self.groups = self.group_spans(low_all)
        self.global_claims(low_all)
        for line in self.text.split("\n"):
            if not line.strip():
                continue
            ls, section = self.line_span(line), None          # a section never crosses a paragraph
            for _, s in sentences(line):
                own = ls or self.lead_span(s)
                if own and not ls:
                    section = own                             # an inline section starts here
                self.sentence_claims(s, s.lower(), own, None if own else section)
        return {"claims": self.claims}

    def global_claims(self, t: str):
        # pauses with a duration and a time: "380 ms at 3.0-3.4 s", "a 740 ms pause at 1.0-1.7 s"
        for m in re.finditer(rf"\b(\d+)\s*ms\b[^.;]{{0,40}}?\b(?:at|from|between)\s+{SPAN}", t):
            span = (m.group(2), m.group(3))
            self.add("pause_duration", "pause", m.group(1), "ms", span)
            self.add("pause_location", "pause", span=span)
        # pauses with a duration only: "a pause of about 300 ms", "pauses of about 400 ms between sentences", "a 1 s pause"
        timed_after = rf"[^.;]{{0,40}}?\b(?:at|from|between)\s+{SPAN}"
        for m in re.finditer(rf"\b(?:pauses?|silences?|gaps?|breaks?)\s+(?:of\s+)?{APPROX}{NUM}\s*(ms|milliseconds?|s|secs?|seconds?)\b"
                             rf"|\b{NUM}\s*(ms|milliseconds?|s|seconds?)\s+(?:pause|silence|gap|break)\b", t):
            v, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            if re.match(timed_after, t[m.end(): m.end() + 60]):
                continue                                     # already read with its time above
            unit = "ms" if u.startswith("m") else "s"
            if float(v) * (1 if unit == "ms" else 1000) < 200:
                continue                                     # shorter than the scorer's shortest pause
            self.add("pause_duration", "pause", v, unit)
        if re.search(r"\bno (?:pauses?|silences?)\b[^.;]{0,40}\b200\s*ms\b|\bwithout (?:any )?pauses?\b|\bno pauses?\b", t):
            self.add("pause_presence", "no pauses of 200 ms or more")
        if m := re.search(r"\b(\d+)\s+(?:continuous\s+)?breath\s+groups?\b", t):
            n = m.group(1)
            self.add("breath_group", f"{COUNT_WORD.get(n, n)} groups", n, "count")
        if m := re.search(rf"\bmedian (?:pitch|f0)\b[^.;\d]{{0,25}}?{APPROX}{NUM}\s*hz\b", t):
            self.add("median_f0", "median pitch", m.group(1), "Hz")
        # explicit pitch levels: "lowest at 221 Hz from 0.1-3.0 s"
        for m in re.finditer(rf"\b(lowest|highest)\b(?: pitch| point| f0)?(?: of the clip)?[^.;\d]{{0,20}}?{APPROX}{NUM}\s*hz\b"
                             rf"(?:[^.;\d]{{0,15}}?\b(?:from|at|between|in|during)\s+{SPAN})?", t):
            if m.group(3):                                   # untimed ones are read per sentence (scoped) below
                self.add("pitch_level", f"{m.group(1)} pitch", m.group(2), "Hz", (m.group(3), m.group(4)))
        # loudness over the clip
        if re.search(r"\bloudness\b[^.;]{0,60}\b(no change|unchanged|constant|consistent|steady|stable|even|uniform)\b"
                     r"|\bno (?:significant )?(?:dynamic|loudness) (?:shifts?|changes?)\b"
                     r"|\b(?:constant|consistent|steady|even|stable|uniform) (?:loudness|volume)\b", t):
            self.add("loudness_stability", "constant")
        elif m := re.search(r"\bloudness\b[^.;]{0,40}\b(drops?|falls?|decreases?|fades?|rises?|increases?|grows?)\b", t):
            down = m.group(1).startswith(("drop", "fall", "decreas", "fade"))
            self.add("loudness_stability", "loudness drop" if down else "loudness rise")
        # channel ("on a phone" is a recording device, not a telephone line: not read)
        if re.search(r"\bnarrowband telephone|\btelephone[- ]like\b|\btelephone (?:line|call|channel)\b|\bphone line\b", t):
            self.add("phone_channel", "narrowband telephone")
        if m := re.search(rf"\bcut[- ]?off\b[^.;\d]{{0,30}}?{APPROX}{NUM}\s*khz\b|\b(?:cut|band|energy)[^.;\d]{{0,30}}?"
                          rf"\b(?:up to|near|at|around|above)\s*{APPROX}{NUM}\s*khz\b", t):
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
        """Background noise: kind (hum / hiss / mixed) and level (words, or 'N dB below the voice'). A negated
        background ("no background", "no noise") gives no claim."""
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
            db = re.search(rf"{NUM}\s*(?:db|decibels?)\s+below\s+(?:the|his|her|their)?\s*voice", s)
            if not (kind or level or db):
                continue
            label = " ".join(x for x in (kind, level) if x) or "background noise"
            self.add("noise_floor", label, db.group(1) if db else None, "dB" if db else None)
            if kind == "low hum or rumble":
                self.add("steady_background_sound", "low hum or rumble")
            elif kind == "broadband hiss":
                self.add("steady_background_sound", "persistent hiss")
            return

    def room(self, t: str):
        """Room class only (dry / small room / reverberant); a stated decay time is not turned into a number."""
        if re.search(r"\b(?:no|without any|without|with no)\s+(?:clear |audible |noticeable |real |obvious )?(?:room )?"
                     r"(?:tail|reverb\w*|echo)\b|\bdry (?:acoustic|room|space|environment|recording|studio)\b|\banechoic\b", t):
            self.add("reverberation_presence", "no reverberation")
        elif re.search(r"\bsmall (?:room|space|enclosed)\b|\bshort (?:reverberation |room |reverb )?tail\b", t):
            self.add("room_size", "small room")
        elif re.search(r"\b(?:noticeable|audible|clearly audible|clear|strong|long|heavy|bright|lots of|a lot of|plenty of)\b"
                       r"[^.;]{0,25}?\b(?:reverberation|reverb|echo)\b|\breverberant\b|\blingers?\b|\blarge (?:room|hall|space)\b"
                       r"|\bhall\b|\brings? for\b", t):
            self.add("reverberation_presence", "audible reverberation")

    def sentence_claims(self, s: str, t: str, scope, section=None):
        def where(pos):
            return scope or self.near_span(s, pos) or section

        def wheres(pos) -> list:
            """Every span a claim at pos applies to: the sentence scope; else the phrases its clause names by order
            (one claim per phrase); else the nearest span, else the section (or untimed)."""
            if scope:
                return [scope]
            a, b = clause_of(t, pos)
            ords = self.ordinal_spans(t[a:b])
            return ords or [self.near_span(s, pos) or section]
        taken = []                                           # character ranges already read (phrase ends vs moves)

        def free(m):
            return not any(m.start() < b and a < m.end() for a, b in taken)
        # timed silence of a section: "8.8-9.3 s: silence.", "7.5-8.5 s: a pause."
        if scope and re.match(rf"\s*(?:from\s+)?{SPAN}\s*[:,]?\s*(?:a |an )?(?:short |brief |long |complete |total )?"
                              rf"(?:pause|silence|gap)\b", t):
            self.add("pause_location", "pause", span=scope)
        # phrase ends: "a phrase end falling about 6 semitones", "phrase end rises about 1 semitone"
        for m in re.finditer(rf"\bphrase[- ]end(?:ing)?\b[^.;\d]{{0,12}}?\b(falling|falls|fall|rising|rises|rise|level|flat)\b"
                             rf"(?:[^.;\d]{{0,15}}?{APPROX}{NUM}\s*semitones?)?", t):
            d = "falling" if m.group(1).startswith("fall") else "rising" if m.group(1).startswith("ris") else "level"
            for sp in wheres(m.start()):
                self.add("phrase_ending_type", f"{d} phrase end", m.group(2) if d != "level" else None,
                         "st" if m.group(2) and d != "level" else None, sp)
            taken.append((m.start(), m.end()))
        # pitch moves with a size: "a fall of approximately 4 semitones", "the final question rises by about 5 semitones";
        # strict: two or more sized moves in one clause are a melodic pattern -> none of them
        moves = [m for m in re.finditer(rf"\b(fall|drop|decline|rise|falls|drops|rises|declines)\b(?:\s+of|\s+by)?\s+"
                                        rf"{APPROX}{NUM}\s*semitones?", t) if free(m)]
        per_clause = {}
        for m in moves:
            per_clause.setdefault(clause_of(t, m.start()), []).append(m)
        for ms in per_clause.values():
            if len(ms) > 1:
                continue
            m = ms[0]
            aid = "pitch_rise" if m.group(1).startswith("ris") else "pitch_fall"
            for sp in wheres(m.start()):
                self.add(aid, "rise" if aid == "pitch_rise" else "fall", m.group(2), "st", sp)
            taken.append((m.start(), m.end()))
        # pitch moves without a size, at an ending: "ends in a low fall", "a big rise at the end", "on a slow fall";
        # strict: not in a clause that already has a move, not rise-fall compounds, not both directions in one clause
        bare = []
        for m in re.finditer(r"\bend(?:s|ing)?\s+(?:in|on|with)\s+(?:a|an)\s+(?:[a-z]+\s+){0,2}?(fall|rise|drop)\b"
                             r"|\b(?:a|an)\s+(?:[a-z]+\s+){0,2}?(rise|fall)\s+at\s+the\s+end\b"
                             r"|\bon\s+a\s+(?:[a-z]+\s+)?(fall|rise)\b|\b(rising|falling)\s+(?:at the end|terminal|ending)\b", t):
            w = next(g for g in m.groups() if g)
            word_end = m.end(m.lastindex)
            if t[word_end: word_end + 1] == "-" or t[max(0, m.start(m.lastindex) - 1): m.start(m.lastindex)] == "-":
                continue
            bare.append((m, "rise" if w.startswith("ris") else "fall"))
        for ck in {clause_of(t, m.start()) for m, _ in bare}:
            here = [(m, d) for m, d in bare if clause_of(t, m.start()) == ck]
            if ck in per_clause or any(a < x.end() and x.start() < b for x in moves for a, b in [ck]) or \
                    len({d for _, d in here}) > 1 or not all(free(m) for m, _ in here):
                continue
            m, d = here[0]
            for sp in wheres(m.start()):
                self.add("pitch_rise" if d == "rise" else "pitch_fall", d, span=sp)
        # level contour; strict: not in a sentence that also states a pitch move ("a level contour through ..., then a
        # sharp rise of six semitones on 'ho'": the scorer reads the contour from the phrase-end move, so they clash)
        has_move = bool(moves) or bool(bare) or any(re.search(r"fall|ris", m.group(1)) for m in re.finditer(
            r"\bphrase[- ]end(?:ing)?\b[^.;\d]{0,12}?\b(falling|falls|fall|rising|rises|rise|level|flat)\b", t))
        if not has_move and (m := re.search(
                r"\blevel contours?\b|\bcontours? (?:stays|remains|is)?\s*(?:relatively |generally |mostly )?(?:level|flat)\b"
                r"|\bholding a level\b|\bflat contour\b|\bmonotone\b|\b(?:almost |held )?(?:on|at) one pitch\b"
                r"|\bno (?:pitch )?movement\b", t)):
            for sp in wheres(m.start()):
                self.add("pitch_contour", "level contour", span=sp)
        # range: "range about 8.3 semitones", "within about 5 semitones", "over about an octave" (= 12 semitones)
        for m in re.finditer(rf"\brange\b[^.;\d]{{0,40}}?{APPROX}{NUM}\s*semitones?|\bwithin\s+{APPROX}{NUM}\s*semitones?", t):
            sp = where(m.start())
            label = "narrow range" if "narrow" in t[max(0, m.start() - 20): m.end()] else (
                "wide range" if re.search(r"wid", t[max(0, m.start() - 20): m.end()]) else "range")
            self.add("pitch_range", label, m.group(1) or m.group(2), "st", sp)
        if m := re.search(r"\b(?:over|across|spanning|of|within)\s+(?:about|around|roughly|nearly|almost)?\s*(?:an|one)\s+octave\b", t):
            self.add("pitch_range", "range", "12", "st", where(m.start()))
        # speaking rate
        for m in re.finditer(rf"{NUM}\s*syllables?\s*(?:per|a|an|/|each)\s*(?:second|sec|s)\b", t):
            self.add("speaking_rate", "rate" if where(m.start()) else "average pace", m.group(1), "syll_per_s", where(m.start()))
        # onsets
        for m in re.finditer(r"\b(soft|gentle|gradual|abrupt|sharp|hard)\s+(?:onsets?|starts?)\b"
                             r"|\b(?:begins|starts|launch\w*|enters?|comes in)\s+(abruptly|softly|gently|gradually|smoothly)\b"
                             r"|\b(abrupt)(?:ly)?\s+(?:return|re-?entry|entry|beginning)s?\b", t):
            w = (m.group(1) or m.group(2) or m.group(3))
            kind = "abrupt" if w.startswith(("abrupt", "sharp", "hard")) else "soft"
            for sp in wheres(m.start()):
                self.add("onset_type", f"{kind} onset", span=sp)
        # timed loudness (untimed loudness levels cannot be checked: skipped)
        def loud_spans(pos):
            if scope or self.near_span(s, pos):
                return wheres(pos)
            if section and "'" in t[:pos]:
                return []                                   # describes a quoted word, not the section
            return wheres(pos)
        if m := re.search(r"\bquieter\b|\bsofter than\b|\bquiet (?:start|stretch|phrase)\b|\blower (?:volume|level)\b"
                          r"|\bless loud\b|\bmore softly\b|\bmuch softer\b|\bdb below (?:her|his|the|their) [a-z ]{0,20}projection\b", t):
            for sp in loud_spans(m.start()):
                if sp:
                    self.add("loudness_level", "quieter", span=sp)
        elif m := re.search(r"\blouder\b", t):
            for sp in loud_spans(m.start()):
                if sp:
                    self.add("loudness_level", "louder", span=sp)
        # pitch levels of a timed sentence or section ("Pitch lower, around 210 Hz", "held at one pitch of about 120 Hz")
        sc = scope or section
        if sc:
            for m in re.finditer(rf"{NUM}\s*hz\b", t):
                pre = t[max(0, m.start() - 30): m.start()]
                if "median" in pre or re.search(r"resonan|ring|colou?r|noise|formant|tone at", pre):
                    continue
                lab = ("lowest pitch" if "lowest" in pre else "highest pitch" if "highest" in pre else "pitch level")
                self.add("pitch_level", lab, m.group(1), "Hz", sc)


def parse(description: str) -> dict:
    """description -> raw claims {"claims": [...]} in the converter prompt's format."""
    return Parser(description).parse()
