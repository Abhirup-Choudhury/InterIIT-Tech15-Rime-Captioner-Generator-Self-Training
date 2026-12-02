"""Stage 1 of the parser: one canonical text, so every later pattern sees one spelling per fact.

Every rewrite keeps the description's own numbers (the number-grounding rule later removes any claim whose number is
not in the description), except number WORDS before a unit, which become digits ("five semitones" -> "5 semitones";
schema.desc_numbers counts written-out numbers, so grounding still finds them).

  dashes / spaces / quotes     every dash -> "-", non-breaking space -> " ", curly quotes -> straight
  number words before a unit   "two and a half seconds" -> "2.5 seconds", "a single breath group" -> "1 breath group"
  units                        hertz -> Hz, kilohertz -> kHz, decibels -> dB, milliseconds -> ms,
                               "N st" -> "N semitones", "syll/s", "syl/s", "syllables a second", "syllables/sec",
                               "syllables per second" -> one spelling: "syllables per second"
  spans                        "from 1.2 to 3.4 seconds", "1.2 s to 3.4 s", "1.2 s-3.4 s", "between 1.2 and 3.4 seconds"
                               -> "1.2-3.4 s" (the span pattern of every later stage)"""
import re

NUM = r"(\d+(?:\.\d+)?)"
SPAN = rf"{NUM}\s*(?:-|to|and)\s*{NUM}\s*(?:s|sec|secs|seconds?)\b"
APPROX = r"(?:about|around|roughly|approximately|near|nearly|close to|some|almost|just|only|~)?\s*"
WORDNUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
           "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
           "fifteen": "15", "sixteen": "16", "eighteen": "18", "twenty": "20", "thirty": "30", "forty": "40",
           "fifty": "50", "a single": "1", "single": "1", "half a": "0.5", "half": "0.5", "a couple of": "2",
           "one and a half": "1.5", "two and a half": "2.5", "three and a half": "3.5", "four and a half": "4.5"}
COUNT_WORD = {v: k for k, v in WORDNUM.items() if " " not in k and k not in ("single", "half")}
UNIT_AHEAD = (r"(?:continuous\s+|separate\s+|distinct\s+|short\s+|brief\s+|main\s+)?(?:semitones?|st\b|breath\s+groups?|"
              r"pauses?|groups?|phrases?|seconds?|syllables?|db\b|decibels?|ms\b|milliseconds?|hz\b|hertz)")
RATE = r"syll(?:ables?|s)?\s*(?:/|per|a|an|each|every)\s*(?:second|sec|s)\b"


def normalise(text: str) -> str:
    t = re.sub(r"[‐-―−]", "-", text)
    t = t.replace(" ", " ").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    words = "|".join(sorted(map(re.escape, WORDNUM), key=len, reverse=True))
    t = re.sub(rf"\b({words})\b(?=\s+{UNIT_AHEAD})", lambda m: WORDNUM[m.group(1).lower()], t, flags=re.I)
    t = re.sub(r"\bkilo-?hertz\b", "kHz", t, flags=re.I)
    t = re.sub(r"\bhertz\b", "Hz", t, flags=re.I)
    t = re.sub(r"\bdecibels?\b", "dB", t, flags=re.I)
    t = re.sub(r"\bmilli-?seconds?\b", "ms", t, flags=re.I)
    t = re.sub(rf"{NUM}\s*{RATE}", r"\1 syllables per second", t, flags=re.I)
    t = re.sub(r"(\d)\s+st\b", r"\1 semitones", t)                 # "6 st" (not "1st")
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b",
               r"\1-\2 s", t, flags=re.I)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:secs?|seconds)\b", r"\1 s", t, flags=re.I)
    t = re.sub(r"\bfrom\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b", r"from \1-\2 s", t, flags=re.I)
    t = re.sub(r"\bat\s+(?=from\s+\d+(?:\.\d+)?-)", "", t, flags=re.I)        # "at from 2.8-3.1 s" -> "from 2.8-3.1 s"
    t = re.sub(r"\bbetween\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b", r"between \1-\2 s", t,
               flags=re.I)
    return t


def sentences(line: str) -> list[tuple[int, str]]:
    """(offset, sentence) pieces of a line; splits at '. ' / '! ' / '? ' (decimals like 5.8 have no space after the
    dot; ';' and ':' do not split, so "From 0.1-3.0 s, ...; the pitch rises ..." keeps its time)."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[^\d\s])[.!?]\s+|(?<=\d)\.\s+(?=[A-Z0-9])", line):
        out.append((start, line[start:m.start() + 1]))
        start = m.end()
    if start < len(line):
        out.append((start, line[start:]))
    return out


def clause_of(t: str, pos: int, seps: str = ";") -> tuple[int, int]:
    a = max(t.rfind(c, 0, pos) for c in seps) + 1
    bs = [t.find(c, pos) for c in seps]
    bs = [b for b in bs if b >= 0]
    return a, (min(bs) if bs else len(t))


def subclause_of(t: str, pos: int) -> tuple[int, int]:
    """The comma / semicolon / colon / dash clause around pos, but a comma inside parentheses does not split."""
    depth, cuts = 0, [-1]
    for i, ch in enumerate(t):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and (ch in ";:" or (ch == "," and not t[i + 1: i + 2].isdigit())):
            cuts.append(i)
    cuts.append(len(t))
    for a, b in zip(cuts, cuts[1:]):
        if a < pos <= b or (a < pos and pos < b):
            return a + 1, b
    return 0, len(t)
