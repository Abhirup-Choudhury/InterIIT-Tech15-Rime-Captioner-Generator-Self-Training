"""Regression cases for the rule parser v3: one per phrasing v2 missed (taken from the development misses on
train_25k descriptions), plus the v2 behaviours that must not change. CPU, no model, under a second.

    venv/bin/python -m p3.selftest          # exit 1 if any case fails

A case = (description, [expected claims], [claims that must NOT appear]); a claim is (id, label word, value, start,
end); None matches anything."""
from .parser import parse

HDR = "Read sentence, Hindi, 10.0 s. Three breath groups, 0.0-2.8 s, 3.1-5.0 s and 5.4-10.0 s, separated by pauses. "
CASES = [
    # Hz said of a phrase -> pitch level of that phrase
    (HDR + "The first group (0.0-2.8 s) starts abruptly at a low 211 Hz, falling slightly at the end; the second "
           "(3.1-5.0 s) also begins abruptly, rising marginally to 217 Hz before dropping two semitones.",
     [("pitch_level", None, "211", 0.0, 2.8), ("pitch_level", None, "217", 3.1, 5.0), ("onset_type", "abrupt", None, 0.0, 2.8),
      ("onset_type", "abrupt", None, 3.1, 5.0), ("pitch_contour", "falling", None, 0.0, 2.8), ("pitch_fall", None, "2", 3.1, 5.0)],
     []),
    # distributive onsets by ordinal
    (HDR.replace("Three", "Four").replace("and 5.4-10.0 s", "5.4-7.0 s and 7.5-10.0 s")
     + "Soft onsets mark the first two phrases, shifting to abrupt starts for the latter two.",
     [("onset_type", "soft", None, 0.0, 2.8), ("onset_type", "soft", None, 3.1, 5.0), ("onset_type", "abrupt", None, 5.4, 7.0),
      ("onset_type", "abrupt", None, 7.5, 10.0)],
     [("onset_type", "abrupt", None, 0.0, 2.8)]),
    # rates in any spelling, scoped; a changed pace also gives a timed rate_change
    (HDR + "Pace averages about 6.0 syllables per second, though it slows slightly to 5.3 syll/s in the quiet second "
           "phrase and accelerates back to 6.4 syll/s in the final stretch.",
     [("speaking_rate", None, "6.0", None, None), ("speaking_rate", None, "5.3", 3.1, 5.0), ("rate_change", None, "5.3", 3.1, 5.0),
      ("speaking_rate", None, "6.4", 5.4, 10.0), ("rate_change", None, "6.4", 5.4, 10.0)],
     []),
    # breath group with its span; pauses in seconds
    ("Read sentence, Hindi, 5.0 s. One continuous breath group from 0.0-4.9 s, no pauses of 200 ms or more.",
     [("breath_group", None, "1", 0.0, 4.9), ("pause_presence", "no", None, None, None)], []),
    ("Tamil, 11.9 s. Four breath groups, separated by pauses of 1.34 seconds at 3.9-5.2 s, 0.87 seconds at 6.4-7.3 s.",
     [("pause_duration", None, "1.34", 3.9, 5.2), ("pause_duration", None, "0.87", 6.4, 7.3), ("pause_location", None, None, 6.4, 7.3)],
     []),
    # units spelled out
    ("Tamil, 8.0 s. Median pitch about 130 hertz within a range of roughly 4 st; pace 5.1 syllables a second; band cut off near 4.1 kilohertz.",
     [("median_f0", None, "130", None, None), ("pitch_range", None, "4", None, None), ("speaking_rate", None, "5.1", None, None),
      ("bandwidth_cutoff", None, "4.1", None, None)], []),
    # a list of onsets / contours paired with the phrases named
    ("Hindi, 14.0 s. Phrases at 10.4-10.8 s, 11.0-11.7 s, 12.0-12.6 s, and 12.9-13.6 s are all quieter than the rest, "
     "featuring varied onsets (soft, abrupt, abrupt, soft) and contours (rising 6 st, level, level, rising 1 st).",
     [("onset_type", "soft", None, 10.4, 10.8), ("onset_type", "abrupt", None, 11.0, 11.7), ("onset_type", "soft", None, 12.9, 13.6),
      ("pitch_rise", None, "6", 10.4, 10.8), ("pitch_contour", "level", None, 11.0, 11.7), ("loudness_level", "quieter", None, 12.0, 12.6)],
     []),
    # level contours, timed and untimed
    ("Hindi, 6.0 s. The contour remains level throughout without terminal rises or falls.",
     [("pitch_contour", "level", None, None, None)], []),
    # negations, compounds and word-level moves are not contours (test-set phrasings)
    ("Hindi, 11.0 s. 0.0-0.7 s: 'waah' drawn out on a level pitch, with a breathy onset and no rise at the end. "
     "3.5-7.5 s: the next sentence, still flat, with no pitch rise on it.",
     [("pitch_contour", "level", None, 0.0, 0.7)], [("pitch_contour", "rising", None, None, None)]),
    ("Hindi, 12.0 s. 0-6.5 s, to the baby. Pitch raised, with exaggerated rise-fall contours of about eight semitones on each phrase.",
     [], [("pitch_fall", None, None, None, None), ("pitch_rise", None, None, None, None)]),
    ("Hindi, 12.0 s. 0.0-1.4 s: 'suno, idhar aao' in a normal voice, with a small rise on 'aao'.",
     [], [("pitch_contour", "rising", None, None, None)]),
    # v2 behaviours kept
    ("Hindi, 5.0 s. A wideband recording with no band limit; the room is dry; mixed background noise clearly audible.",
     [("bandwidth_limitation", "no band", None, None, None), ("reverberation_presence", "no", None, None, None),
      ("noise_floor", "mixed", None, None, None)], []),
    ("Hindi, 9.0 s. A rise of about five semitones on 'aao', then a quick drop of about seven semitones.",
     [], [("pitch_rise", None, None, None, None)]),                    # two sized moves in one clause: strict, none
]


def _match(c: dict, want: tuple) -> bool:
    aid, word, value, start, end = want
    return (c["id"] == aid and (word is None or word in c["label"]) and (value is None or c.get("value") == value)
            and (start is None or abs(c.get("start", -9) - start) < 1e-6) and (end is None or abs(c.get("end", -9) - end) < 1e-6))


def run() -> list[str]:
    fails = []
    for i, (desc, want, forbid) in enumerate(CASES):
        got = parse(desc)["claims"]
        for w in want:
            if w[3] is None and w[0] in ("speaking_rate", "pitch_contour", "median_f0", "pitch_range"):
                ok = any(_match(c, w) and "start" not in c for c in got)
            else:
                ok = any(_match(c, w) for c in got)
            if not ok:
                fails.append(f"case {i}: expected {w}; got {[(c['id'], c['label'], c.get('value'), c.get('start'), c.get('end')) for c in got]}")
        for f in forbid:
            if any(_match(c, f) for c in got):
                fails.append(f"case {i}: must not emit {f}")
    return fails


def main() -> int:
    fails = run()
    for f in fails:
        print("FAIL", f)
    print(f"p3 selftest: {len(CASES)} cases, {len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
