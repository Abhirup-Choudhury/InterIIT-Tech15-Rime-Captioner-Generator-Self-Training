"""The control map (pure numpy, both environments): a description's parsed claims (rule parser v3) drawn on the time
axis at the mel frame rate (93.75 fps), so the model does not have to turn "870 ms pause at 6.4-7.3 s" written in
text into frame positions. The SAME function builds the training maps (from each training clip's own description)
and the inference maps (from the test description): no train / test mismatch in how a map looks.

Times are absolute: the descriptions give them in seconds from the clip start, the scorer checks them there, and the
clip length is the stated one (duration predictor). A claim without a time is drawn over the whole clip (a global
value) unless a timed claim of the same kind covers the frame. Everything not stated stays 0 = unknown: every value
channel has a "known" partner, so "not said" never looks like "zero".

Channels (CHANNELS, C = 18):
  0 pause      1 where a pause is described (timed pause spans)
  1 speech     1 inside described speech spans (breath groups / phrases with times)
  2 phrase_pos 0 -> 1 ramp across each run of known speech frames (where phrases start and end)
  3/4  pitch level (semitones re 100 Hz / 12) + known     (timed pitch_level, else the global median_f0)
  5/6  pitch range (semitones / 12) + known               (pitch_range)
  7/8  pitch move (signed semitones / 12) + known         (pitch_rise / pitch_fall / sized phrase endings)
  9/10/11  contour rise / fall / level                    (pitch_contour, phrase_ending_type)
  12/13 speaking rate (syllables per second / 10) + known (rate_change timed, else speaking_rate)
  14/15 loudness (-1 quieter, +1 louder) + known          (loudness_level)
  16/17 onset abrupt / soft over the first 0.1 s from the stated onset time (onset_type)
Groups (GROUPS) are dropped together in training (map dropout, per group and for the whole map).

Version 2 (config maps.version = 2; checkpoints record their version and channels, so a version-1 model keeps its
version-1 maps):
  ("highest" / "lowest" pitch claims stay pitch LEVELS, as in version 1: "the first phrase is highest (about 270 Hz)"
    names the phrase with the highest level among the phrases, checked 30 Nov: against the phrase's 98th pitch
    percentile two thirds of them fail, so they are not peaks)
  - 18 breath: +1 on frames holding a breath inside a pause, -1 on the silent frames of a pause, 0 = unknown. Training
    maps: detected in the clip's own audio (breath_mark). Inference maps: pauses of at least opts.breath_min_s get a
    breath of opts.breath_len_s ending opts.breath_end_gap_s before the pause ends (the training data's typical
    placement, measured by prepare.py), the rest of the pause unknown
  - soft pause edges: the pause channel ramps 0.2 -> 1 over its first and last 50 ms instead of a hard step

verify() (training only): the parts of a training map that disagree with the clip's own audio are set to unknown, so
the model learns that a KNOWN channel is always true (a condition that is sometimes wrong in training teaches the
model to follow it loosely). Checked: pause / speech spans (against the scorer's speech segments), pitch level, range,
moves and contour classes (against the clip's pitch track). Rate, loudness and onsets are kept unverified (counted)."""
import numpy as np

FPS = 24000 / 256
CHANNELS = ["pause", "speech", "phrase_pos", "pitch", "pitch_k", "range", "range_k", "move", "move_k", "rise", "fall",
            "level", "rate", "rate_k", "loud", "loud_k", "onset_abrupt", "onset_soft"]
C = len(CHANNELS)
CHANNELS_V2 = CHANNELS + ["breath"]
IX = {n: i for i, n in enumerate(CHANNELS_V2)}      # version-1 channels keep their positions in version 2
GROUPS = {"pauses": [0, 1, 2], "pitch": [3, 4], "range": [5, 6], "move": [7, 8, 9, 10, 11], "rate": [12, 13],
          "loudness": [14, 15], "onset": [16, 17]}


GROUPS_V2 = {**GROUPS, "breath": [18]}
EDGE = 5                                            # soft pause edges (version 2): ~50 ms ramps


def channels(version: int = 1) -> list[str]:
    return CHANNELS_V2 if version >= 2 else CHANNELS


def groups(version: int = 1) -> dict:
    return GROUPS_V2 if version >= 2 else GROUPS


def st_of_hz(hz: float) -> float:
    return 12.0 * np.log2(max(float(hz), 1.0) / 100.0)


def _num(v):
    try:
        return float(str(v).split("-")[0])
    except (TypeError, ValueError):
        return None


def _span(c: dict, n: int):
    if "start" not in c or "end" not in c:
        return None
    a, b = int(round(float(c["start"]) * FPS)), int(round(float(c["end"]) * FPS))
    a, b = max(0, min(a, n)), max(0, min(b, n))
    return (a, b) if b > a else None


def build(claims: list[dict], n: int, version: int = 1, opts: dict | None = None) -> np.ndarray:
    """claims (parser v3's list) -> (n, C) float32 map for a clip of n mel frames (C = len(channels(version)))."""
    m = np.zeros((n, len(channels(version))), np.float32)
    if n <= 0:
        return m
    whole = (0, n)

    def put(span, cols_vals):
        a, b = span
        for col, v in cols_vals:
            m[a:b, IX[col]] = v

    # global (untimed) first, timed claims overwrite them
    for timed_pass in (False, True):
        for c in claims:
            sp = _span(c, n)
            if (sp is not None) != timed_pass:
                continue
            span = sp or whole
            cid, lab, val = c["id"], (c.get("label") or "").lower(), _num(c.get("value"))
            if cid in ("median_f0", "pitch_level") and val and c.get("unit") == "Hz":
                put(span, [("pitch", st_of_hz(val) / 12), ("pitch_k", 1)])
            elif cid == "pitch_range" and val and c.get("unit") == "st":
                put(span, [("range", val / 12), ("range_k", 1)])
            elif cid in ("pitch_rise", "pitch_fall"):
                sgn = 1 if cid == "pitch_rise" else -1
                cols = [("rise" if sgn > 0 else "fall", 1), ("rise" if sgn < 0 else "fall", 0), ("level", 0)]
                if val is not None and c.get("unit") == "st":
                    cols += [("move", sgn * val / 12), ("move_k", 1)]
                put(span, cols)
            elif cid in ("pitch_contour", "phrase_ending_type"):
                cls = "rise" if "ris" in lab else "fall" if "fall" in lab else "level" if ("level" in lab or "flat" in lab) else None
                if cls:
                    cols = [(k, 1 if k == cls else 0) for k in ("rise", "fall", "level")]
                    if cid == "phrase_ending_type" and val is not None and c.get("unit") == "st":
                        cols += [("move", (val if cls == "rise" else -val if cls == "fall" else 0) / 12), ("move_k", 1)]
                    put(span, cols)
            elif cid in ("speaking_rate", "rate_change") and val and c.get("unit") == "syll_per_s":
                put(span, [("rate", val / 10), ("rate_k", 1)])
            elif cid == "loudness_level" and sp is not None:
                v = -1 if "quiet" in lab else 1 if "loud" in lab else 0
                if v:
                    put(span, [("loud", v), ("loud_k", 1)])
            elif cid == "onset_type" and "start" in c:
                a = max(0, min(n, int(round(float(c["start"]) * FPS))))
                b = min(n, a + int(round(0.1 * FPS)))
                if b > a:
                    kind = "onset_abrupt" if "abrupt" in lab else "onset_soft" if "soft" in lab else None
                    if kind:
                        m[a:b, IX[kind]] = 1
    # speech spans (breath groups with times), then pauses on top
    for c in claims:
        if c["id"] == "breath_group" and (sp := _span(c, n)):
            m[sp[0]:sp[1], IX["speech"]] = 1
    for c in claims:
        if c["id"] in ("pause_location", "pause_duration") and (sp := _span(c, n)):
            m[sp[0]:sp[1], IX["pause"]] = 1
            m[sp[0]:sp[1], IX["speech"]] = 0
    # a single stated breath group with "no pauses": the span is all speech (already set); ramp over speech runs
    _ramp(m)
    if version >= 2:
        o = {"breath_min_s": 0.5, "breath_len_s": 0.3, "breath_end_gap_s": 0.05, **(opts or {})}
        for a, b in _runs(m[:, IX["pause"]]):
            if (b - a) / FPS >= o["breath_min_s"]:
                e = b - int(round(o["breath_end_gap_s"] * FPS))
                s0 = max(a + 1, e - int(round(o["breath_len_s"] * FPS)))
                if e > s0:
                    m[s0:e, IX["breath"]] = 1
        soften(m)
    return m


def soften(m: np.ndarray):
    """Version 2: the pause channel ramps 0.2 -> 1 over EDGE frames at each end of a pause run."""
    for a, b in _runs(m[:, IX["pause"]]):
        k = min(EDGE, (b - a) // 3)
        if k >= 2:
            m[a:a + k, IX["pause"]] = np.linspace(0.2, 1, k, dtype=np.float32)
            m[b - k:b, IX["pause"]] = np.linspace(1, 0.2, k, dtype=np.float32)


def breath_mark(m: np.ndarray, rel_db: np.ndarray, f0_st: np.ndarray, min_frames: int = 8) -> dict:
    """Training maps (version 2): inside every known pause run, frames 12-35 dB below the clip's loud speech that are
    unvoiced, in runs of at least min_frames (~85 ms), are a breath (+1); the other pause frames are silent (-1).
    rel_db = frame level re the clip's p95, at the mel frame times. -> per-pause records for the statistics."""
    recs = []
    for a, b in _runs(m[:, IX["pause"]]):
        cand = (rel_db[a:b] > -35) & (rel_db[a:b] < -12) & np.isnan(f0_st[a:b])
        m[a:b, IX["breath"]] = -1
        got = []
        for x, y in _runs(cand.astype(np.float32)):
            if y - x >= min_frames:
                m[a + x:a + y, IX["breath"]] = 1
                got.append((x, y))
        recs.append({"pause_s": (b - a) / FPS, "breath": bool(got),
                     "breath_s": sum(y - x for x, y in got) / FPS if got else 0.0,
                     "end_gap_s": ((b - a) - got[-1][1]) / FPS if got else None})
    return recs


def _runs(x: np.ndarray):
    """[(start, end)] of the runs of x > 0."""
    out, a = [], None
    for i, v in enumerate(x > 0):
        if v and a is None:
            a = i
        elif not v and a is not None:
            out.append((a, i))
            a = None
    if a is not None:
        out.append((a, len(x)))
    return out


def _ramp(m: np.ndarray):
    m[:, IX["phrase_pos"]] = 0
    for a, b in _runs(m[:, IX["speech"]]):
        m[a:b, IX["phrase_pos"]] = np.linspace(0, 1, b - a, dtype=np.float32) if b - a > 1 else 0.5


def claims_of(description: str) -> list[dict]:
    """Parser v3's claims + the description's phrase spans (p3.timeline.phrase_spans: "three breath groups, 0.0-2.8 s,
    3.1-5.0 s and ...") as timed speech spans. A "phrase" span that is really a described pause is overwritten by the
    pause in build() (pauses are drawn after speech)."""
    from p3.parser import parse
    from p3.text import normalise
    from p3.timeline import clip_length, phrase_spans
    t = normalise(description)
    spans = phrase_spans(t, clip_length(t))
    return parse(description)["claims"] + [{"id": "breath_group", "label": "phrase", "start": a, "end": b} for a, b in spans]


def from_description(description: str, n: int, version: int = 1, opts: dict | None = None) -> np.ndarray:
    return build(claims_of(description), n, version, opts)


def speech_frames(segments_s: list, n: int) -> np.ndarray:
    """Measured speech segments (the scorer's, seconds) -> (n,) bool."""
    s = np.zeros(n, bool)
    for a, b in segments_s or []:
        s[max(0, int(round(a * FPS))):min(n, int(round(b * FPS)))] = True
    return s


def verify(m: np.ndarray, speech: np.ndarray, f0_st: np.ndarray, tol_st: float = 3.0) -> tuple[np.ndarray, dict]:
    """(map, measured speech (n,) bool, measured pitch track (n,) semitones re 100 Hz, nan = unvoiced) -> (map with the
    disagreeing parts set to unknown, counts)."""
    m = m.copy()
    st = {"pause_spans": 0, "pause_dropped": 0, "speech_spans": 0, "speech_dropped": 0, "pitch_spans": 0,
          "pitch_dropped": 0, "range_spans": 0, "range_dropped": 0, "move_spans": 0, "move_dropped": 0}
    for a, b in _runs(m[:, IX["pause"]]):
        st["pause_spans"] += 1
        if np.mean(~speech[a:b]) < 0.5:
            m[a:b, GROUPS["pauses"]] = 0
            if m.shape[1] > C:
                m[a:b, IX["breath"]] = 0
            st["pause_dropped"] += 1
    for a, b in _runs(m[:, IX["speech"]]):
        st["speech_spans"] += 1
        if np.mean(speech[a:b]) < 0.5:
            m[a:b, GROUPS["pauses"]] = 0
            st["speech_dropped"] += 1
    voiced = ~np.isnan(f0_st)

    def segs(kcol):                     # runs of known frames holding one constant value
        k, v = m[:, IX[kcol]] > 0, m[:, IX[kcol] - 1].copy()
        out, a, n = [], None, len(k)
        for i in range(n + 1):
            if a is not None and (i == n or not k[i] or v[i] != v[a]):
                out.append((a, i))
                a = None
            if i < n and k[i] and a is None:
                a = i
        return out
    for a, b in segs("pitch_k"):
        st["pitch_spans"] += 1
        v = voiced[a:b]
        if v.sum() < 5 or abs(np.median(f0_st[a:b][v]) - 12 * m[a, IX["pitch"]]) > tol_st:
            m[a:b, GROUPS["pitch"]] = 0
            st["pitch_dropped"] += 1
    for a, b in segs("range_k"):
        st["range_spans"] += 1
        v = voiced[a:b]
        if v.sum() < 10 or abs(np.subtract(*np.percentile(f0_st[a:b][v], [90, 10])) - 12 * m[a, IX["range"]]) > tol_st:
            m[a:b, GROUPS["range"]] = 0
            st["range_dropped"] += 1
    cls = m[:, [IX["rise"], IX["fall"], IX["level"]]].sum(1) > 0
    for a, b in _runs(cls.astype(np.float32) + m[:, IX["move_k"]]):
        st["move_spans"] += 1
        d = _move(f0_st[a:b])
        ok = d is not None
        if ok and m[a, IX["move_k"]] > 0:
            want = 12 * m[a, IX["move"]]
            ok = abs(d - want) <= tol_st + 0.5 * abs(want)
        if ok and m[a, IX["rise"]] > 0:
            ok = d > 0.5
        if ok and m[a, IX["fall"]] > 0:
            ok = d < -0.5
        if ok and m[a, IX["level"]] > 0:
            ok = abs(d) < 2.0
        if not ok:
            m[a:b, GROUPS["move"]] = 0
            st["move_dropped"] += 1
    _ramp(m)
    return m, st


def _move(f0: np.ndarray):
    """Pitch movement of a span: median of its last third minus its first third (voiced frames), None if too few."""
    n = len(f0)
    if n < 6:
        return None
    a, b = f0[: n // 3], f0[-(n // 3):]
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return None
    return float(np.median(b) - np.median(a))
