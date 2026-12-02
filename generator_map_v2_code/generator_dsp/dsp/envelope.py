"""Onsets and loudness, on the scorer's own phrases (speech segments of describe_clip.measure).

Onset (the scorer: frames from the phrase start until the level is within 3 dB of the phrase median; <= 3 frames of
10 ms = abrupt, else soft):
  soft wanted   a 90 ms raised-cosine fade-in at the phrase start
  abrupt wanted the slow rise before the phrase reaches its level is attenuated 40 dB (so the phrase now starts at its
                full level); skipped when that rise is longer than caps.gate_s (it would remove a consonant)
Loudness:
  quieter phrase  gain so the phrase sits 9.5 dB under the clip's loudest frames (the scorer's rule: -7 dB)
  louder phrase   gain up to the loudest level
  steady / drop / rise  a gain step between the first and second half of the speech, crossfaded over 0.5 s
Gains are clipped to +-caps.gain_db (counted). The renderer keeps the peak below full scale afterwards."""
import numpy as np

from . import paths  # noqa: F401
from relevance.checks import has, lab, match_segment, parse_value, timed
from .audio import frames_db, gain_curve


def _want_onset(a: dict) -> str | None:
    l = lab(a)
    abrupt, soft = has(l, "abrupt", "sharp", "hard"), has(l, "soft", "gentle", "gradual")
    if a["atomic_id"] == "abrupt_onset" and not soft:
        abrupt = True
    return None if abrupt == soft else ("abrupt" if abrupt else "soft")


def onset(y, sr, m, fails, atomics, caps, rng=None):
    segs = m.get("segments") or []
    plan = {}                          # segment index -> wanted onset; timed claims own their phrase (all claims, so a
    onsets = [a for a in atomics if a["atomic_id"] in ("onset_type", "abrupt_onset")]       # passing one is kept)
    for a in sorted(onsets, key=lambda a: not timed(a)):
        want = _want_onset(a)
        if want is None:
            continue
        if timed(a):
            g = match_segment(a, m, by="start")
            if g is not None:
                plan.setdefault(segs.index(g), want)
        else:
            for i, g in enumerate(segs):
                plan.setdefault(i, want)
    plan = {i: w for i, w in plan.items() if segs[i].get("onset") and segs[i]["onset"] != w}
    if not plan:
        return None, {"skipped": "no phrase to change"}
    t, db = frames_db(y, sr)
    gain, done, skipped = np.ones(len(y)), 0, 0
    for i, want in plan.items():
        g = segs[i]
        a0, b0 = g["start_s"], g["end_s"]
        if want == "soft":
            n0, n1 = int(max(0, a0 - 0.01) * sr), int(min(len(y), (a0 + 0.09) * sr))
            ramp = 0.03 + 0.97 * (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, max(1, n1 - n0))))
            gain[n0:n1] *= ramp
            done += 1
        else:
            fr = (t >= a0) & (t <= b0)
            if not fr.any():
                continue
            med = float(np.median(db[fr]))
            k0 = int(np.searchsorted(t, a0))
            hit = next((j for j in range(k0, min(len(db), k0 + 60)) if db[j] >= med - 3), None)
            if hit is None:
                continue
            t_hit = float(t[hit])
            if t_hit - a0 > caps["gate_s"]:
                skipped += 1
                continue
            gain *= gain_curve(len(y), sr, [(a0 - 0.03, t_hit - 0.012, 0.01)], ramp_ms=8)
            done += 1
    if not done:
        return None, {"skipped": f"{skipped} onset(s) beyond the gate cap"}
    return y * gain, {"phrases": done, "capped": skipped}


def loudness(y, sr, m, fails, atomics, caps, rng=None):
    segs = m.get("segments") or []
    cap = caps["gain_db"]
    regions, halves, capped, done = [], [], 0, []
    for a in fails:
        l = lab(a)
        if a["atomic_id"] == "loudness_level" and timed(a):
            g = match_segment(a, m)
            if g is None or g.get("level_db_vs_loudest") is None:
                continue
            x = g["level_db_vs_loudest"]
            want = "quieter" if has(l, "quiet", "soft", "fall", "drop") else "louder" if has(l, "loud", "strong") else None
            if want is None:
                continue
            d = (-9.5 - x) if want == "quieter" else (-0.5 - x)
            dc = float(min(cap, max(-cap, d)))
            capped += int(dc != d)
            regions.append((g["start_s"] - 0.02, g["end_s"] + 0.05, 10 ** (dc / 20)))
            done.append(a["atomic_id"])
        elif a["atomic_id"] == "loudness_stability" and m.get("loudness_change_db") is not None and segs:
            x, rng_v = m["loudness_change_db"], parse_value(a.get("value"))
            if has(l, "steady", "constant", "stable", "consistent", "unchanged", "even", "no change", "uniform"):
                want = 0.0
            elif has(l, "drop", "fall", "decreas", "quieter", "fade", "softer"):
                want = -(abs(rng_v[1]) if rng_v else 6.0)
            elif has(l, "rise", "increas", "louder", "grow"):
                want = abs(rng_v[1]) if rng_v else 6.0
            else:
                continue
            d = want - x
            dc = float(min(cap, max(-cap, d)))
            capped += int(dc != d)
            mid = (segs[0]["start_s"] + segs[-1]["end_s"]) / 2
            halves.append((mid, len(y) / sr + 1, 10 ** (dc / 20)))
            done.append(a["atomic_id"])
    if not regions and not halves:
        return None, {"skipped": "no loudness claim this action can use"}
    g = gain_curve(len(y), sr, regions, ramp_ms=30) * gain_curve(len(y), sr, halves, ramp_ms=250)
    return y * g, {"edited": done, "capped": capped}
