"""Event-Conditioned Temporal Reward (paper eq. 4-5).

For each anchor (event description, reference interval) the examiner reads the caption and returns the interval the
caption gives for that event, a single time point, or null. Score = temporal IoU with the reference; null -> 0.
A point t (predicted or reference) is expanded to [max(0, t - w), t + w].
R_ECTR = mean over anchors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class ECTRResult:
    reward: float
    n: int
    found: int = 0                       # anchors for which the examiner returned a usable interval
    per_anchor: dict = field(default_factory=dict)   # aid -> {"pred", "ref", "tiou"}


def expand_point(t: float, w: float, duration: float | None = None) -> tuple[float, float]:
    lo, hi = max(0.0, t - w), t + w
    if duration is not None:
        hi = min(hi, duration)
    return lo, hi


def parse_interval(pred, w: float, duration: float | None = None) -> tuple[float, float] | None:
    """Examiner output -> (start, end) or None.

    Accepts [s, e], {"start": s, "end": e}, a single number / [t] / {"time": t} (a point), or null.
    Rejects NaN, negatives, reversed intervals and anything starting after the clip ends.
    """
    if pred is None:
        return None
    if isinstance(pred, dict):
        if pred.get("start") is not None and pred.get("end") is not None:
            pred = [pred["start"], pred["end"]]
        elif pred.get("time") is not None:
            pred = pred["time"]
        elif pred.get("start") is not None:
            pred = pred["start"]
        else:
            return None
    try:
        if isinstance(pred, (int, float)) and not isinstance(pred, bool):
            s = e = float(pred)
        elif isinstance(pred, (list, tuple)) and len(pred) == 1:
            s = e = float(pred[0])
        elif isinstance(pred, (list, tuple)) and len(pred) == 2:
            s, e = float(pred[0]), float(pred[1])
        else:
            return None
    except (TypeError, ValueError):
        return None
    if any(math.isnan(x) or math.isinf(x) for x in (s, e)) or s < 0 or e < s:
        return None
    if duration is not None and s > duration + 0.5:
        return None
    if e - s < 1e-9:                                   # a point timestamp
        s, e = expand_point(s, w, duration)
    elif duration is not None:
        e = min(e, max(duration, s))
    return (s, e) if e > s else None


def tiou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def reference_interval(anchor: dict, w: float, duration: float | None = None) -> tuple[float, float]:
    if anchor.get("kind") == "point" or anchor["end"] - anchor["start"] < 1e-9:
        return expand_point(anchor["start"], w, duration)
    return float(anchor["start"]), float(anchor["end"])


def ectr_reward(anchors: list[dict], predictions: dict, point_half_width_s: float = 0.25,
                duration: float | None = None) -> ECTRResult:
    """`anchors`: the clip's anchor items (need "aid", "start", "end", "kind"). `predictions`: aid -> interval."""
    res = ECTRResult(reward=0.0, n=len(anchors))
    if not anchors:
        return res
    total = 0.0
    for a in anchors:
        ref = reference_interval(a, point_half_width_s, duration)
        pred = parse_interval(predictions.get(a["aid"]), point_half_width_s, duration)
        score = tiou(pred, ref) if pred is not None else 0.0
        if pred is not None:
            res.found += 1
        total += score
        res.per_anchor[a["aid"]] = {"pred": pred, "ref": ref, "tiou": score}
    res.reward = total / len(anchors)
    return res
