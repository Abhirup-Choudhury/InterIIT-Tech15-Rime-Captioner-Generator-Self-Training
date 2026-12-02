"""Timeline: re-time the generated speech to the description's phrases and pauses.

The description gives pauses as time spans ("870 ms at 6.4-7.3 s"), counts ("four breath groups") or a pace. The
generated audio has its own gaps. Steps:
  1. cut candidates in the generated speech: its existing pauses (best), and deep energy valleys between syllables
     (word boundaries, if caps.valley_cuts) when there are not enough pauses
  2. a monotone alignment (dynamic programming) matches described pauses to candidates by their position in the
     speech (fraction of speech time); a described pause with no usable candidate is dropped and counted
  3. rebuild: lead-in, phrase, pause, phrase, ... Each phrase is stretched toward its described duration with Praat's
     "Lengthen (overlap-add)" (pitch kept), the factor clipped to caps.stretch (clipping counted). Pauses get their
     described duration, filled with the clip's own room tone. Gaps the description does not have are shortened
     below the scorer's 0.2 s pause rule.
Without timed pauses: an untimed pause / breath-group count, "no pauses", or a pace (global stretch).
caps.pauses = false (caps "no_pauses"): steps 1-3 never run; only the pace part does (phrases whose described rate
fails, then the overall rate), so no pause is cut into the speech, inserted, shortened or filled with room tone."""
import numpy as np
import parselmouth
from parselmouth.praat import call

from . import paths  # noqa: F401
from relevance.checks import Undecided, count_target, has, is_negative, lab, match_segment, parse_value, timed
from .audio import concat, frames_db, room_tone

SHORT_GAP_S = 0.12        # an unwanted gap becomes this long (the scorer counts pauses from 0.2 s)
MARGIN_S = 0.03           # audio kept on each side of a pause that is cut out (release and next onset)
SKIP_COST = 25.0          # alignment: cost of leaving a described pause unplaced


def _secs(v: float, unit: str | None) -> float:
    return v if unit == "s" else v / 1000.0


def described_pauses(atomics: list[dict]) -> tuple[list[list[float]], bool, int | None, list[float]]:
    """(timed pause spans, 'no pauses' asked, untimed pause count, untimed pause durations in s)."""
    spans, no_pause, count, durs = [], False, None, []
    for a in atomics:
        aid, label = a["atomic_id"], lab(a)
        if aid in ("pause_duration", "pause_location", "pause_presence"):
            if is_negative(label):
                no_pause = no_pause or (aid == "pause_presence" and not timed(a))
                continue
            if timed(a):
                s, e = float(a["start"]), a.get("end")
                e = float(e) if e is not None else None
                rng = parse_value(a.get("value")) if aid == "pause_duration" else None
                if (e is None or e <= s) and rng:
                    e = s + _secs((rng[0] + rng[1]) / 2, a.get("unit"))
                if e is None or e <= s:
                    e = s + 0.3
                spans.append([s, e])
            elif aid == "pause_duration" and (rng := parse_value(a.get("value"))):
                durs.append(_secs((rng[0] + rng[1]) / 2, a.get("unit")))
        elif aid == "pause_frequency" and not timed(a):
            try:
                count = 0 if is_negative(label) else count_target(a)
            except Undecided:
                pass
        elif aid == "breath_group" and not timed(a) and count is None:
            try:
                count = max(0, count_target(a) - 1)
            except Undecided:
                pass
    merged = []
    for s, e in sorted(spans):
        if merged and s < merged[-1][1] - 0.05:          # the same pause stated twice (duration + location)
            merged[-1] = [min(merged[-1][0], s), max(merged[-1][1], e)]
        else:
            merged.append([s, e])
    return merged, no_pause, count, durs


def described_rate(atomics: list[dict]) -> float | None:
    for a in atomics:
        if a["atomic_id"] in ("speaking_rate", "syllables_per_second") and not timed(a):
            rng = parse_value(a.get("value"))
            if rng:
                return (rng[0] + rng[1]) / 2
    return None


def lengthen(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Duration x factor, pitch unchanged (Praat PSOLA overlap-add)."""
    if len(x) < int(0.06 * sr) or abs(factor - 1) < 0.03:
        return x
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    return call(snd, "Lengthen (overlap-add)", 75, 600, float(factor)).values[0]


def candidates(y: np.ndarray, sr: int, segs: list, valley_cuts: bool) -> list[dict]:
    """Cut points, as {pos: speech time before the cut, t0, t1: real cut interval, q: quality 0..1, kind}."""
    out, before = [], np.cumsum([0.0] + [b - a for a, b in segs])
    for i in range(len(segs) - 1):
        out.append({"pos": float(before[i + 1]), "t0": segs[i][1], "t1": segs[i + 1][0], "q": 1.0, "kind": "pause"})
    if valley_cuts:
        t, db = frames_db(y, sr)
        ds = np.convolve(db, np.ones(3) / 3, mode="same")
        for i, (a, b) in enumerate(segs):
            ks = [k for k in range(int((a + 0.15) / 0.01), int((b - 0.15) / 0.01)) if 3 <= k < len(ds) - 3
                  and ds[k] <= ds[k - 3:k + 4].min()]
            found = []
            for k in ks:
                depth = min(ds[max(0, k - 15):k].max(), ds[k + 1:k + 16].max()) - ds[k]
                if depth >= 12:
                    found.append((depth, k))
            kept = []
            for depth, k in sorted(found, reverse=True):          # deepest first, at least 120 ms apart
                if all(abs(k - k2) >= 12 for _, k2 in kept):
                    kept.append((depth, k))
            for depth, k in kept:
                tk = float(t[k])
                out.append({"pos": float(before[i] + tk - a), "t0": tk, "t1": tk,
                            "q": 0.35 + min(0.45, (depth - 12) / 40), "kind": "valley"})
    return sorted(out, key=lambda c: c["pos"])


def align(cands: list[dict], fracs: list[float], total: float) -> list[tuple[int, int]]:
    """Monotone matching of described pause positions (speech-time fractions) to candidates: [(target j, cand c)]."""
    K, Cn = len(fracs), len(cands)
    if K == 0 or Cn == 0:
        return []
    cost = lambda c, j: ((cands[c]["pos"] / total - fracs[j]) / 0.05) ** 2 + 2 * (1 - cands[c]["q"])
    D = np.full((K + 1, Cn + 1), np.inf)
    D[0, :] = 0.0
    for j in range(1, K + 1):
        D[j, 0] = j * SKIP_COST
    B = np.zeros((K + 1, Cn + 1), dtype=int)
    for j in range(1, K + 1):
        for c in range(1, Cn + 1):
            opts = (D[j, c - 1], D[j - 1, c] + SKIP_COST, D[j - 1, c - 1] + cost(c - 1, j - 1))
            B[j, c] = int(np.argmin(opts))
            D[j, c] = opts[B[j, c]]
    pairs, j, c = [], K, Cn
    while j > 0 and c > 0:
        if B[j, c] == 0:
            c -= 1
        elif B[j, c] == 1:
            j -= 1
        else:
            pairs.append((j - 1, c - 1))
            j, c = j - 1, c - 1
    return sorted(pairs)


def _pace(y, sr, m, fails, segs, clip, info):
    """No pause to place: stretch the phrases whose described pace fails (rate_change), and the whole speech when the
    overall pace fails (speaking_rate)."""
    local, capped = [], 0
    for a in fails:
        if a["atomic_id"] != "rate_change" or not timed(a):
            continue
        g = match_segment(a, m)
        if g is None or not g.get("syllables_per_s"):
            continue
        rng, unit = parse_value(a.get("value")), a.get("unit")
        if rng and (unit == "syll_per_s" or (unit == "pct" and 1 <= rng[1] <= 15)):
            want = (rng[0] + rng[1]) / 2
        else:
            l, mean = lab(a), m.get("syllables_per_s")
            slow, fast = has(l, "slow", "decelerat"), has(l, "fast", "acceler", "quick", "speed")
            if slow == fast or not mean:
                continue
            want = mean * (0.8 if slow else 1.2)
        r = g["syllables_per_s"] / want
        local.append((g["start_s"], g["end_s"], clip(r)))
        capped += int(clip(r) != r)
    glob = None
    if any(a["atomic_id"] in ("speaking_rate", "syllables_per_second") and not timed(a) for a in fails):
        r_now, r_want = m.get("syllables_per_s"), described_rate(fails)
        if r_now and r_want:
            glob = clip(r_now / r_want)
            capped += int(glob != r_now / r_want)
    if not local and glob is None:
        return None, {**info, "skipped": "no timeline target this action can use"}
    pieces, cur = [], 0.0
    for s0, e0, r in sorted(local):
        a0, b0 = max(cur, s0 - 0.02), min(len(y) / sr, e0 + 0.02)
        pieces += [y[int(cur * sr):int(a0 * sr)], lengthen(y[int(a0 * sr):int(b0 * sr)], sr, r)]
        cur = b0
    pieces.append(y[int(cur * sr):])
    out = concat(pieces, sr)
    if glob:
        lead = int(max(0, segs[0][0] - 0.05) * sr)
        out = np.concatenate([out[:lead], lengthen(out[lead:], sr, glob)])
    info.update(local_stretch=[round(x[2], 3) for x in local], global_stretch=glob, capped=capped)
    return out, info


def _shorten_gaps(y, sr, a, b, segs, keep, rng):
    """Audio of [a, b] with every gap between segs inside it (except `keep`) cut to SHORT_GAP_S."""
    pieces, cur = [], a
    for i in range(len(segs) - 1):
        g0, g1 = segs[i][1], segs[i + 1][0]
        if g0 < a or g1 > b or (g0, g1) in keep or g1 - g0 <= SHORT_GAP_S + 2 * MARGIN_S:
            continue
        pieces += [y[int(cur * sr):int((g0 + MARGIN_S) * sr)],
                   room_tone(y, sr, SHORT_GAP_S - 2 * MARGIN_S, rng)]
        cur = g1 - MARGIN_S
    pieces.append(y[int(cur * sr):int(b * sr)])
    return concat(pieces, sr)


def apply(y: np.ndarray, sr: int, m: dict, fails: list[dict], atomics: list[dict], caps: dict,
          rng: np.random.Generator):
    segs = [list(s) for s in m.get("speech_segments_s") or []]
    if not segs:
        return None, {"skipped": "no speech found"}
    smin, smax = caps["stretch"]
    clip = lambda r: float(min(smax, max(smin, r)))
    spans, no_pause, count, durs = described_pauses(atomics)
    total = sum(b - a for a, b in segs)
    info = {"described_pauses": len(spans)}
    gaps = [(segs[i][1], segs[i + 1][0]) for i in range(len(segs) - 1)]
    if not caps.get("pauses", True):            # caps "no_pauses": never cut, insert, shorten or fill a pause
        return _pace(y, sr, m, fails, segs, clip, {**info, "pauses": "off (caps.pauses false): pace only"})

    # --- targets: timed spans, else an untimed count (evenly spread), else "no pauses", else pace only
    if spans:
        lead = float(min(0.6, max(0.05, segs[0][0])))
        starts = [lead] + [e for _, e in spans]
        ends = [s for s, _ in spans]
        D = [max(0.15, e - s) for s, e in zip(starts[:-1], ends)]          # described phrase durations before each pause
        tail = float(np.median(D)) if D else total
        fr = np.cumsum(D) / (sum(D) + tail)
        cands = candidates(y, sr, segs, caps["valley_cuts"])
        pairs = align(cands, list(fr), total)
        pause_len = [e - s for s, e in spans]
    elif count is not None and count != len(gaps) or (no_pause and gaps):
        n = 0 if no_pause else count
        cands = candidates(y, sr, segs, caps["valley_cuts"] and n > len(gaps))
        if n <= len(gaps):                                    # keep the n longest gaps
            longest = sorted(range(len(gaps)), key=lambda i: gaps[i][1] - gaps[i][0], reverse=True)[:n]
            keep_c = [c for c, cd in enumerate(cands) if cd["kind"] == "pause" and
                      any(abs(cd["t0"] - gaps[i][0]) < 1e-6 for i in longest)]
            pairs = list(enumerate(sorted(keep_c)))
            pause_len = [cands[c]["t1"] - cands[c]["t0"] for c in sorted(keep_c)]
        else:
            fr = [(j + 1) / (n + 1) for j in range(n)]
            pairs = align(cands, fr, total)
            dflt = float(np.median(durs)) if durs else 0.45
            pause_len = [dflt] * n
        lead, D = float(min(0.6, max(0.05, segs[0][0]))), None
    else:
        return _pace(y, sr, m, fails, segs, clip, info)

    # --- rebuild: lead-in, phrase, pause, phrase, ...
    cut_ids = [c for _, c in pairs]
    keep = {(cands[c]["t0"], cands[c]["t1"]) for c in cut_ids if cands[c]["kind"] == "pause"}
    bounds, prev = [], segs[0][0] - MARGIN_S
    for c in cut_ids:
        cd = cands[c]
        m0 = MARGIN_S if cd["kind"] == "pause" else 0.0
        bounds.append((prev, cd["t0"] + m0))
        prev = cd["t1"] - m0
    bounds.append((prev, min(len(y) / sr, segs[-1][1] + 0.05)))
    phrases = [_shorten_gaps(y, sr, max(0.0, a), b, segs, keep, rng) for a, b in bounds]
    ratios, capped = [], 0
    if D is not None:
        for i, ((j, c), ph) in enumerate(zip(pairs, phrases[:-1])):
            prev_end = spans[pairs[i - 1][0]][1] if i > 0 else lead          # end of the previous PLACED pause
            want = max(0.15, spans[j][0] - prev_end)
            r = want / max(1e-3, len(ph) / sr)
            ratios.append(clip(r))
            capped += int(clip(r) != r)
    r_last = float(np.median(ratios)) if ratios else 1.0
    out = [room_tone(y, sr, lead, rng)]
    for i, ph in enumerate(phrases):
        out.append(lengthen(ph, sr, ratios[i] if i < len(ratios) else r_last))
        if i < len(pairs):
            j, c = pairs[i]
            m0 = 2 * MARGIN_S if cands[c]["kind"] == "pause" else 0.0
            out.append(room_tone(y, sr, max(0.05, pause_len[j] - m0), rng))
    out.append(room_tone(y, sr, 0.3, rng))
    info.update(placed=len(pairs), unplaced=(len(spans) if spans else len(pause_len)) - len(pairs),
                valley_cuts=sum(cands[c]["kind"] == "valley" for c in cut_ids), stretch=[round(r, 3) for r in ratios],
                capped=capped)
    return concat(out, sr), info
