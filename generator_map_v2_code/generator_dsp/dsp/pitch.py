"""Pitch: Praat PSOLA manipulation of the generated voice toward the described pitch.

Edits, all on Praat's pitch tier in semitones, then overlap-add resynthesis (duration and voice unchanged):
  - median: shift to the described median (median_f0 / timed pitch_level in Hz), capped at caps.pitch_shift_st
  - range: scale the contour around its median by k = described / measured range, k clipped to caps.range_scale
  - phrase ends: the last 0.3 s of a phrase moved so its final rise / fall / level matches (pitch_fall, pitch_rise,
    falling / rising_intonation, phrase_ending_type, pitch_contour); the move clipped to caps.final_move_st
Global edits use untimed claims, local ones (with 40 ms crossfades) the phrase a timed claim points at. A claim whose
edit exceeds its cap gets the capped edit and is counted."""
import numpy as np
import parselmouth
from parselmouth.praat import call

from . import paths  # noqa: F401
from relevance.checks import TOL, Undecided, direction, lab, match_segment, move_value, need_value, seg_or_last, timed

FINAL_DEFAULT_ST = 2.5      # a described rise / fall without a number: aim past the scorer's 1 st threshold


def _target_move(a: dict) -> float | None:
    """Wanted final pitch move (st) for a phrase-end claim."""
    aid = a["atomic_id"]
    if aid in ("pitch_rise", "pitch_fall"):
        d = "rise" if aid == "pitch_rise" else "fall"
    else:
        d = direction(lab(a)) or {"rising_intonation": "rise", "falling_intonation": "fall"}.get(aid)
    if d is None:
        return None
    if d == "level":
        return 0.0
    v, _ = move_value(a)
    mag = abs(v) if v is not None else FINAL_DEFAULT_ST
    return mag if d == "rise" else -mag


def plan(y: np.ndarray, sr: int, m: dict, fails: list[dict], caps: dict):
    """The wanted pitch tier: (plan, info). plan = {snd, manip, tt, st, new} with tt the Praat pitch-tier times, st the
    tier in semitones re 100 Hz and new the wanted tier; None (and info says why) when no edit applies. `apply`
    resynthesises it with PSOLA; generator_flow resynthesises the same wanted tier with its flow-matching editor."""
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    manip = call(snd, "To Manipulation", 0.01, 60, 500)
    pt = call(manip, "Extract pitch tier")
    n = int(call(pt, "Get number of points"))
    if n < 10:
        return None, {"skipped": "no pitch"}
    tt = np.array([call(pt, "Get time from index", i) for i in range(1, n + 1)])
    st = 12 * np.log2(np.array([call(pt, "Get value at index", i) for i in range(1, n + 1)]) / 100.0)
    med = float(np.median(st))
    cap_shift, (kmin, kmax), cap_move = caps["pitch_shift_st"], caps["range_scale"], caps["final_move_st"]
    capped, done = 0, []

    def clipv(v, lo, hi):
        nonlocal capped
        w = float(min(hi, max(lo, v)))
        capped += int(w != v)
        return w

    def window(t0, t1, ramp=0.04):
        w = np.clip(np.minimum((tt - (t0 - ramp)) / ramp, ((t1 + ramp) - tt) / ramp), 0, 1)
        return w

    new = st.copy()
    # 1. global median and range (untimed claims)
    shift, k = 0.0, 1.0
    for a in fails:
        aid = a["atomic_id"]
        try:
            if aid == "median_f0" and not timed(a) and m.get("median_pitch_hz"):
                lo, hi = need_value(a, ("Hz", None))
                shift = clipv(12 * np.log2(((lo + hi) / 2) / m["median_pitch_hz"]), -cap_shift, cap_shift)
                done.append(aid)
            elif aid == "pitch_range" and not timed(a) and m.get("pitch_range_semitones"):
                lo, hi = need_value(a, ("st", None))
                if m["pitch_range_semitones"] > 0.5:
                    k = clipv(((lo + hi) / 2) / m["pitch_range_semitones"], kmin, kmax)
                    done.append(aid)
        except Undecided:
            continue
    new = med + k * (new - med) + shift
    # 2. per phrase (timed claims): median and range of the phrase the claim points at
    for a in fails:
        aid = a["atomic_id"]
        if aid not in ("median_f0", "pitch_level", "pitch_range") or not timed(a):
            continue
        g = match_segment(a, m)
        if g is None:
            continue
        w = window(g["start_s"], g["end_s"])
        sel = w > 0.99
        if sel.sum() < 5:
            continue
        lmed = float(np.median(new[sel]))
        try:
            if aid in ("median_f0", "pitch_level"):
                lo, hi = need_value(a, ("Hz", None))
                d = clipv(12 * np.log2(((lo + hi) / 2) / 100.0) - lmed, -cap_shift, cap_shift)
                new = new + w * d
            else:
                lo, hi = need_value(a, ("st", None))
                if g.get("range_semitones") and g["range_semitones"] > 0.5:
                    kk = clipv(((lo + hi) / 2) / (g["range_semitones"] * k), kmin, kmax)
                    new = new + w * ((lmed + kk * (new - lmed)) - new)
        except Undecided:
            continue
        done.append(aid)
    # 3. phrase-final moves
    ends = [a for a in fails if a["atomic_id"] in ("pitch_rise", "pitch_fall", "phrase_ending_type", "rising_intonation",
                                                   "falling_intonation", "phrase_final_change", "pitch_contour")]
    for a in ends:
        want = _target_move(a)
        if want is None:
            continue
        if a["atomic_id"] == "pitch_contour" and not timed(a):
            segs = [g for g in m.get("segments") or [] if g.get("final_pitch_move_semitones") is not None]
        else:
            g = match_segment(a, m) if a["atomic_id"] == "pitch_contour" else seg_or_last(a, m)
            segs = [g] if g is not None and g.get("final_pitch_move_semitones") is not None else []
        for g in segs:
            x = g["final_pitch_move_semitones"] * k
            if want == 0.0 and abs(x) <= TOL["final_move_st"] * 0.7:
                continue
            delta = clipv(want - x, -cap_move, cap_move)
            inside = (tt >= g["start_s"]) & (tt <= g["end_s"])
            if inside.sum() < 5:
                continue
            t_end = float(tt[inside].max())
            ramp = np.clip((tt - (t_end - 0.34)) / 0.12, 0, 1) * inside      # reach the move 0.22 s before the end
            new = new + ramp * delta
        done.append(a["atomic_id"])
    if not done:
        return None, {"skipped": "no pitch claim this action can use"}
    return {"snd": snd, "manip": manip, "tt": tt, "st": st, "new": new}, \
        {"edited": sorted(set(done)), "shift_st": round(shift, 2), "range_k": round(k, 2), "capped": capped}


def apply(y: np.ndarray, sr: int, m: dict, fails: list[dict], atomics: list[dict], caps: dict, rng=None):
    p, info = plan(y, sr, m, fails, caps)
    if p is None:
        return None, info
    snd, manip, tt, new = p["snd"], p["manip"], p["tt"], p["new"]
    tier = call("Create PitchTier", "new", snd.xmin, snd.xmax)
    for t, s in zip(tt, new):
        call(tier, "Add point", float(t), float(100.0 * 2 ** (s / 12)))
    call([manip, tier], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)").values[0]
    return (out[:len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))), info
