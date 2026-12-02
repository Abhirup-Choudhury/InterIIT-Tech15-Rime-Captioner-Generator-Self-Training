"""Stage 2 of the parser: the clip's phrase structure, and which phrase(s) every position in a sentence talks about.

  clip length     the first sentence's "..., 19.9 s." (the captioner's header), else the last span's end
  phrases         the breath-group spans listed in one sentence ("Six breath groups (0.0-0.8 s, 1.7-2.8 s, ...)"),
                  else derived from the timed pauses and the clip length, else the phrase spans the text names
  references      every place a sentence names phrases: an explicit time span ("the first group (0.0-2.8 s)",
                  "the one from 3.4-4.1 s", "those from 4.7-5.4 s and 6.0-6.7 s": one reference with two spans), or
                  an ordinal ("the second phrase", "the first two phrases", "the latter two", "the final stretch",
                  "the next stretch", "the penultimate phrase", "subsequent phrases", "both phrases")
  scope_at(pos)   the phrase(s) a claim at pos applies to: the nearest reference in its own comma clause (before or
                  after it); else the last reference before it in the sentence; else none (the caller then uses the
                  sentence's lead span, its section, or no time)
Spans that belong to a pause ("a 320 ms pause at 2.8-3.1 s", "(at 13.6-13.9 s)"), to the breath-group list, or to a
Hz range are never references."""
import re

from .text import NUM, SPAN, WORDNUM, subclause_of

ORD = {"first": 0, "opening": 0, "initial": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5,
       "seventh": 6, "eighth": 7, "ninth": 8, "tenth": 9, "final": -1, "last": -1, "closing": -1, "penultimate": -2}
NOUN = r"(?:phrases?|groups?|breath groups?|stretch(?:es)?|segments?|parts?|sections?|utterances?|chunks?|bursts?|lines?|sentences?)"
COUNT = r"(\d+|two|three|four|five|six|seven|eight)"


def _f(x: str) -> float:
    return float(x)


def clip_length(t: str) -> float | None:
    """The captioner's header ("Read sentence, Hindi, 5.0 s."), else "lasting 11.9 s" / "an 11.9 s clip", else the
    latest time the text names (so the last phrase of a header-less description still has an end)."""
    if m := re.match(r"[^.;]{0,80}?(\d+(?:\.\d+)?)\s*s\s*[.;]", t):
        return float(m.group(1))
    if m := re.search(r"\b(?:lasting|lasts|duration of|runs? for|total of|in total)\s+(?:about |around |roughly )?(\d+(?:\.\d+)?)\s*s\b"
                      r"|\b(\d+(?:\.\d+)?)[- ]?s(?:econd)? (?:clip|recording|utterance)\b", t):
        return float(m.group(1) or m.group(2))
    ends = [float(m.group(2)) for m in re.finditer(SPAN, t)]
    return max(ends) if ends else None


# a pause with a duration and a time: "380 ms at 3.0-3.4 s", "a 740 ms pause at 1.0-1.7 s", "a 0.5 s pause at ...",
# "a pause of 0.5 s at ..." (a bare "N s" is a pause only next to the word pause / silence / gap / break)
PAUSE_TIMED = (rf"\b{NUM}\s*ms\b[^.;]{{0,40}}?\b(?:at|from|between)\s+{SPAN}"
               rf"|\b{NUM}\s*s\s+(?:pause|silence|gap|break)\b[^.;]{{0,25}}?\b(?:at|from|between)\s+{SPAN}"
               rf"|\b(?:pause|silence|gap|break)s?\s+of\s+(?:about |around |roughly |nearly |almost )?{NUM}\s*s\b[^.;]{{0,25}}?\b(?:at|from|between)\s+{SPAN}")


def _span_of(m):
    g = [x for x in m.groups() if x is not None]
    return _f(g[-2]), _f(g[-1])


def _pause_spans(t: str) -> list[tuple[float, float]]:
    out = []
    for m in re.finditer(PAUSE_TIMED, t):
        out.append(_span_of(m))
    for m in re.finditer(rf"{SPAN}\s*[:,]?\s*(?:a |an )?(?:short |brief |long )?(?:pause|silence|gap)\b", t):
        out.append((_f(m.group(1)), _f(m.group(2))))
    return sorted(set(out))


def _is_pause_time(t: str, m) -> bool:
    """A span that is a pause's own time: "a 320 ms pause at 2.8-3.1 s", "pauses of 940 ms at 0.8-1.7 s", "(at 13.6-13.9 s)"."""
    before = t[max(0, m.start() - 40): m.start()]
    near = t[max(0, m.start() - 14): m.start()]
    return bool(re.search(r"(?:\d\s*ms|\d\s*s\s+(?:pause|silence|gap|break)|pause|silence|gap|break)[^.;]{0,30}$", before)
                and re.search(r"\b(?:at|from|between)\s*$|\(\s*(?:at\s*)?$", near))


def phrase_spans(t: str, clip: float | None) -> list[tuple[float, float]]:
    for sent in re.split(r"(?<=[^\d\s])[.!?]\s+", t):
        if not re.search(r"breath groups?|phrases|groups", sent):
            continue
        spans = []
        for m in re.finditer(SPAN, sent):
            if _is_pause_time(sent, m):
                continue
            spans.append((_f(m.group(1)), _f(m.group(2))))
        if len(spans) >= 2 and re.search(r"\bbreath groups?\b|\b\d+ (?:phrases|groups)\b", sent):
            return spans
    pauses = _pause_spans(t)
    if pauses and clip:
        edges = [0.0] + [x for p in pauses for x in p] + [clip]
        out = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2) if edges[i + 1] > edges[i]]
        if len(out) >= 2:
            return out
    return []


class Refs:
    """The phrase references of one sentence (lower-cased, normalised)."""

    def __init__(self, t: str, groups: list[tuple[float, float]], last_idx: list):
        self.t, self.groups, self.last = t, groups, last_idx       # last_idx: [index] shared across the description
        self.items: list[tuple[int, int, list]] = []               # (start pos, end pos, spans)
        self._explicit()
        self._ordinals()
        self.items.sort()

    def index_of(self, sp) -> int | None:
        for i, g in enumerate(self.groups):
            if abs(g[0] - sp[0]) <= 0.25 and abs(g[1] - sp[1]) <= 0.25:
                return i
        return None

    def _explicit(self):
        t = self.t
        ms = []
        for m in re.finditer(SPAN, t):
            if _is_pause_time(t, m):
                continue                                             # a pause's own time
            if re.search(r"\bbreath groups?\s*\([^)]*$", t[max(0, m.start() - 120): m.start()]):
                continue                                             # the breath-group list
            ms.append(m)
        i = 0
        while i < len(ms):                                           # "4.7-5.4 s and 6.0-6.7 s": one reference
            j = i
            while j + 1 < len(ms) and re.fullmatch(r"\s*(?:,|and|,\s*and|&|or)\s*", t[ms[j].end(): ms[j + 1].start()]):
                j += 1
            spans = [(_f(m.group(1)), _f(m.group(2))) for m in ms[i: j + 1]]
            self.items.append((ms[i].start(), ms[j].end(), spans))
            i = j + 1

    def _ordinals(self):
        t, g = self.t, self.groups
        if len(g) < 2:
            return
        pats = [
            (rf"\b(?:both|all(?: \d+| two| three| four| five| six| seven| eight)?) (?:of the )?{NOUN}\b", lambda m: list(g)),
            (rf"\b(?:first|opening|initial) {COUNT} {NOUN}\b", lambda m: g[: self._n(m.group(1))]),
            (rf"\b(?:last|final|closing|latter) {COUNT}(?: {NOUN})?\b", lambda m: g[-self._n(m.group(1)):]),
            (rf"\b(?:the )?(?:subsequent|remaining|following|later) {NOUN}\b", lambda m: g[(self.last[0] + 1):] if self.last[0] is not None else None),
            (rf"\bthe next(?: {NOUN})?\b", lambda m: [g[self.last[0] + 1]] if self.last[0] is not None and self.last[0] + 1 < len(g) else None),
            (rf"\bthe (?:(?:quiet|loud|short|long|brief|slow|fast|quieter|louder|soft|next|very|same)\s+)?(first|opening|initial|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|final|last|closing|penultimate)\b(?! half| two| three| four| \d)(?:\s+(?:\w+\s+)?{NOUN})?",
             lambda m: [g[ORD[m.group(1)]]] if -len(g) <= ORD[m.group(1)] < len(g) else None),
        ]
        taken = []
        for p, fn in pats:
            for m in re.finditer(p, t):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                if re.match(r"\s*\(?\s*" + SPAN, t[m.end(): m.end() + 25]):
                    continue                                         # "the first group (0.0-2.8 s)": the span is the reference
                sp = fn(m)
                if sp:
                    self.items.append((m.start(), m.end(), list(sp)))
                    taken.append((m.start(), m.end()))

    def _n(self, w: str) -> int:
        return int(WORDNUM.get(w, w))

    def scope_at(self, pos: int) -> list | None:
        if not self.items:
            return None
        a, b = subclause_of(self.t, pos)
        own = [it for it in self.items if a <= it[0] < b]
        if own:
            after = [it for it in own if it[0] >= pos and re.search(
                r"\b(?:in|during|over|for|across|at|on|throughout|from|by)\s+$", self.t[pos: it[0]])
                and not re.search(r"[,;]", self.t[pos: it[0]])]
            if after:                                                # "6.4 syll/s in the final stretch"
                return self._use(min(after, key=lambda it: it[0]))
            best = min(own, key=lambda it: (it[0] - pos) if it[0] >= pos else (pos - it[1]))
            return self._use(best)
        before = [it for it in self.items if it[1] <= pos]
        return self._use(before[-1]) if before else None

    def _use(self, it):
        if len(it[2]) == 1:
            i = self.index_of(it[2][0])
            if i is not None:
                self.last[0] = i
        return it[2]
