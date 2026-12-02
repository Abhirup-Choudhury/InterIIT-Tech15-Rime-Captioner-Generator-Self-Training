"""Deterministic clean-up of the merged claims of one description (after the 5 group calls).

Each rule is generic (no clip- or word-list tuning) and was verified on prompts_4/5 outputs (bottleneck audit):
  R1 verbatim      evidence not verbatim: match >= 0.75 -> evidence repaired to the description's own words;
                   below 0.75 (fabricated / bled from the prompt) -> drop
  R2 refuted       a claim WITHOUT a number, value other / unmapped (or a note naming the atom), whose note says
                   the fact does not fit -> drop
  R3 nothing-else  a non-event claim whose evidence is only "Nothing else happens"     -> drop
  R4 cross-group   an other / unmapped claim WITHOUT a number whose evidence is (mostly) the evidence of a proper,
                   non-change claim from ANOTHER group (the fact belongs there)        -> drop
  R5 change-absent a change claim with polarity absent (static facts are not changes)  -> drop
  R6 duplicate     same (atom, value, number, start, end, polarity) as an earlier claim -> drop;
                   phrase_pitch "other" with the same number and span as a highest/lowest claim -> drop
  R7 onset-point   onset with a span -> start = end = start (onsets are moments)       -> fix
  R8 no-cue        change / timbre / artifact whose evidence has no word of the atom's definition (a shift; a
                   resonance or colour; a recording defect) -> drop. Measured on prompts_6: 10/10 artifact hits were
                   narrowband or digital silence restated, 1/1 timbre was "attitude", the change hits were static facts
  R9 span          breath_group / pause whose evidence is a time span different from the claim's span (spans worked
                   out from the pause times) -> drop
  R10 pace         speaking_rate fast below the clip's average / slow above it -> value average (self-contradiction)
  R11 note         note longer than 160 characters (reasoning dumped into the note) -> cut to 160
postprocess() returns (kept claims, log rows). The raw claims stay in the groups table.
Copied unchanged from the reference converter/common/postprocess.py (only the import path of calib.evaluate differs).
"""
import json
import re

from .calib.evaluate import content, found_in

POSTPROCESS_VERSION = "pp-3"
CUES = {
    "change": re.compile(r"becom|shift|drop|rise|rising|rose|fall|falling|fell|accelerat|slow|speed|quicken|settl|build|"
                         r"grow|from\b.*\bto\b|\bthen\b|\bafter\b|later|second half|first half|increas|decreas|chang|"
                         r"turn|recover|return|dip|jump|softer|louder|quieter|fade|tighten|loosen|widen|narrow|climb|"
                         r"sink|lift|toward|progress|transition|end(?:s|ing)? with|by the end|gradual", re.I),
    "timbre": re.compile(r"resonan|timbre|bright|dark|warm|thin|hollow|chest|formant|colou?r|mellow|rich|deep|forward", re.I),
    "artifact": re.compile(r"compress|bitrate|codec|clip|muffl|distort|buzz|crackl|dropout|glitch|artifact|artefact|"
                           r"static|garbl", re.I),
}
EV_SPAN = re.compile(r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)\s*s\b")
NOTE_MAX = 160
REPAIR_MIN = 0.75          # same cut-off as the scorer's grounded check


def _repair(ev, description):
    """The description's own words for a near-verbatim quote: the longest matching run, widened to whole words."""
    from difflib import SequenceMatcher
    d = description
    m = SequenceMatcher(None, ev.lower(), d.lower(), autojunk=False).find_longest_match(0, len(ev), 0, len(d))
    a, b = m.b, m.b + m.size
    while a > 0 and d[a - 1].isalnum():
        a -= 1
    while b < len(d) and d[b].isalnum():
        b += 1
    return d[a:b].strip(" ,.;:")
REFUTE = re.compile(r"\bnot\b|rather than|does not fit|isn't|is no ", re.I)
NOTHING_ELSE = re.compile(r"^\W*nothing else (happens|occurs)\W*$", re.I)


def _key(c):
    return json.dumps([c["atom"], c.get("value"), c.get("number"), c.get("start"), c.get("end"), c.get("polarity")])


def _is_other(c):
    return c.get("value") == "other" or c["atom"] == "unmapped"


def _names_atom(note, atom):
    words = {atom, atom.replace("_", " ")} | set(atom.split("_"))
    return any(re.search(r"\bnot\b[^.]{0,20}\b" + re.escape(w) + r"\b", note, re.I) for w in words if len(w) > 3)


def postprocess(claims, description):
    """claims: list of claim dicts, each with a '_group' key (the call that produced it)."""
    log, kept = [], []

    def drop(c, rule, why):
        log.append({"rule": rule, "group": c.get("_group"), "atom": c["atom"], "value": c.get("value"),
                    "evidence": c.get("evidence", ""), "note": c.get("note", ""), "why": why})

    proper = [c for c in claims if not _is_other(c)]
    for c in claims:
        ev, note = c.get("evidence", ""), c.get("note") or ""
        score = found_in(ev, description)
        if score < REPAIR_MIN:
            drop(c, "R1 verbatim", f"evidence not in the description (match {score:.2f})")
            continue
        if score < 1.0:
            new = _repair(ev, description)
            log.append({"rule": "R1 repair", "group": c.get("_group"), "atom": c["atom"], "value": c.get("value"),
                        "evidence": ev, "note": "", "why": f"evidence -> {new!r} (match {score:.2f})"})
            c = dict(c, evidence=new)
            ev = new
        has_num = c.get("number") is not None
        if not has_num and note and REFUTE.search(note) and (_is_other(c) or _names_atom(note, c["atom"])):
            drop(c, "R2 refuted", "note says the fact does not fit")
            continue
        if c["atom"] != "event" and NOTHING_ELSE.match(ev):
            drop(c, "R3 nothing-else", "'Nothing else happens' only supports event any absent")
            continue
        if _is_other(c) and not has_num:
            et = set(content(ev))
            owner = next((p for p in proper if p.get("_group") != c.get("_group") and p["atom"] != "change" and et
                          and len(et & set(content(p.get("evidence", "")))) >= 0.8 * len(et)), None)
            if owner:
                drop(c, "R4 cross-group", f"fact belongs to {owner['_group']}:{owner['atom']}")
                continue
        if c["atom"] == "change" and c.get("polarity") == "absent":
            drop(c, "R5 change-absent", "static fact is not a change")
            continue
        if c["atom"] in CUES and not CUES[c["atom"]].search(ev):
            drop(c, "R8 no-cue", f"evidence has no word of the {c['atom']} definition")
            continue
        sp = EV_SPAN.findall(ev)
        if c["atom"] in ("breath_group", "pause") and sp and c.get("start") is not None and not any(
                abs(float(a) - c["start"]) < 0.06 and abs(float(b) - (c.get("end") if c.get("end") is not None else c["start"])) < 0.06
                for a, b in sp):
            drop(c, "R9 span", f"span {c['start']}-{c.get('end')} is not the quoted span")
            continue
        if note and len(note) > NOTE_MAX:
            log.append({"rule": "R11 note", "group": c.get("_group"), "atom": c["atom"], "value": c.get("value"),
                        "evidence": ev, "note": note[:80], "why": f"note cut from {len(note)} characters"})
            c = dict(c, note=note[:NOTE_MAX].rsplit(" ", 1)[0])
        kept.append(c)

    avg = [c["number"] for c in kept if c["atom"] == "speaking_rate" and c.get("start") is None and c.get("number")]
    for i, c in enumerate(kept):
        if c["atom"] == "speaking_rate" and avg and c.get("start") is not None and c.get("number") is not None:
            if (c.get("value") == "fast" and c["number"] < avg[0]) or (c.get("value") == "slow" and c["number"] > avg[0]):
                log.append({"rule": "R10 pace", "group": c.get("_group"), "atom": "speaking_rate", "value": c.get("value"),
                            "evidence": c.get("evidence", ""), "note": "", "why": f"{c['number']} vs clip average {avg[0]} -> average"})
                kept[i] = dict(c, value="average")

    out, seen = [], set()
    extremes = {(c.get("number"), c.get("start"), c.get("end")) for c in kept
                if c["atom"] == "phrase_pitch" and c.get("value") in ("highest", "lowest")}
    for c in kept:
        k = _key(c)
        if k in seen:
            drop(c, "R6 duplicate", "same claim already kept")
            continue
        if c["atom"] == "phrase_pitch" and c.get("value") == "other" and (c.get("number"), c.get("start"), c.get("end")) in extremes:
            drop(c, "R6 duplicate", "same pitch already kept as highest/lowest")
            continue
        seen.add(k)
        if c["atom"] == "onset" and c.get("start") is not None and c.get("end") not in (None, c["start"]):
            log.append({"rule": "R7 onset-point", "group": c.get("_group"), "atom": "onset", "value": c.get("value"),
                        "evidence": c.get("evidence", ""), "note": "", "why": f"end {c['end']} -> {c['start']}"})
            c = dict(c, end=c["start"])
        out.append(c)
    return out, log
