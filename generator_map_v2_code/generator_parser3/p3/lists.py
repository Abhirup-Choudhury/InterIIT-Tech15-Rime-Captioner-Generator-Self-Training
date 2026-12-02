"""Stage 4 of the parser: lists that give one value per phrase, in order.

    "... 11.0-11.7 s, 12.0-12.6 s, and 12.9-13.6 s are all quieter than the rest, featuring varied onsets (soft,
     abrupt, abrupt, soft) and contours (rising 6 semitones, level, level, rising 1 semitones)"

find() returns (kind, items, position) for every parenthesised list of onsets / contours / endings with two or more
items; the parser pairs the items with the phrases the clause names (p3.timeline), and only when the counts are equal
(otherwise nothing is emitted, and the skip is counted). list_ranges() marks the lists' text, so the other extractors
do not read their words a second time."""
import re

KIND = {"onset": "onset", "onsets": "onset", "start": "onset", "starts": "onset", "contour": "contour",
        "contours": "contour", "ending": "ending", "endings": "ending", "phrase ending": "ending", "phrase endings": "ending"}
PAT = r"\b(phrase endings?|onsets?|starts|contours?|endings?)\s*\(([^()]*)\)"


def _items(body: str) -> list[str]:
    parts = [p.strip() for p in re.split(r",\s*(?:and\s+)?|\s+and\s+|;\s*", body) if p.strip()]
    return parts


def find(t: str) -> list[tuple[str, list[str], int]]:
    out = []
    for m in re.finditer(PAT, t):
        items = _items(m.group(2))
        if len(items) >= 2:
            out.append((KIND[m.group(1)], items, m.start()))
    return out


def list_ranges(t: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(PAT, t) if len(_items(m.group(2))) >= 2]
