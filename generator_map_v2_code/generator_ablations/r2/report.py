"""Night ranking (main venv): every candidate summarised from the scorer's stored tables, on what the judge-free
"nojudge" profile measures exactly like "dev": the MEASURED checks (DSP + ASR routes) and CER. The judge cannot tell
real speech from ours (0.942 vs 0.949, generator_analysis/reports/loss_breakdown.md), so ranking on the measured
part loses nothing; and it compares fairly with stored dev-profile runs (their measured rows are the same rows).

  measured      share of measured checks met (undecided = not met), x 5 = "measured points"
  by type       share met per item type (pitch, timing, morphology, source, channel, space)
  cer_hi/ta, broken, intelligibility points
  voices        counted voices among K: samples whose MEASURED share >= gate, ECAPA complete linkage at 0.25
                (single linkage too); voices among all samples (no gate)
  pause texture f5ctrl.stats.pause_texture (real speech: -37..-51 dB, breath 0.09-0.30, onset 29-40 dB)
    venv/bin/python -m r2.report --name <job>      (writes reports/<job>.md / .json from runs/<job>/*.json)"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import paths

paths.setup_eval()
TYPES = ("pitch", "timing", "morphology", "source", "channel", "space")


def summary(res: Path, ids=None, K: int = 4, gate: float = 0.8, texture: bool = True) -> dict:
    import pyarrow.parquet as pq
    from metrics.diversity import count_speakers
    res = Path(res)
    items = pq.read_table(res / "items.parquet", columns=["clip_id", "language", "cer_mean"]).to_pylist()
    if ids is not None:
        ids = set(ids)
        items = [i for i in items if i["clip_id"] in ids]
    keep = {i["clip_id"] for i in items}
    lang = {i["clip_id"]: i["language"] for i in items}
    ch = [c for c in pq.read_table(res / "checks.parquet", columns=["clip_id", "k", "item_type", "route", "met"]).to_pylist()
          if c["clip_id"] in keep and c["k"] < K and c["route"] in ("dsp", "asr")]
    sm = [s for s in pq.read_table(res / "samples.parquet", columns=["clip_id", "k", "cer", "broken"]).to_pylist()
          if s["clip_id"] in keep and s["k"] < K]
    per_s, per_t = defaultdict(list), defaultdict(list)
    for c in ch:
        v = 1.0 if c["met"] is True else 0.0
        per_s[(c["clip_id"], c["k"])].append(v)
        per_t[c["item_type"]].append(v)
    meas = float(np.mean([v for c in per_s.values() for v in c])) if per_s else None
    cer = {L: float(np.mean([s["cer"] for s in sm if lang[s["clip_id"]] == L and s["cer"] is not None] or [np.nan]))
           for L in ("hindi", "tamil")}
    z = np.load(res / "features.npz")
    E = {(str(c), int(k)): e for c, k, e in zip(z["clip_id"], z["k"], z["ecapa"])}
    cnt = {"complete": [], "single": [], "all_complete": []}
    for cid in keep:
        ks = [k for k in range(K) if (cid, k) in E]
        p = [E[(cid, k)] for k in ks if np.mean(per_s.get((cid, k), [0])) >= gate]
        for m in ("complete", "single"):
            cnt[m].append(count_speakers(np.array(p), 0.25, m) if p else 0)
        cnt["all_complete"].append(count_speakers(np.array([E[(cid, k)] for k in ks]), 0.25, "complete") if ks else 0)
    item_cer = [i["cer_mean"] for i in items if i["cer_mean"] is not None]
    out = {"items": len(keep), "K": K, "measured_share": meas, "measured_points": None if meas is None else 5 * meas,
           **{f"share_{t}": round(float(np.mean(per_t[t])), 3) for t in TYPES if per_t.get(t)},
           "cer_hi": cer["hindi"], "cer_ta": cer["tamil"], "intelligibility": max(0.0, 1 - float(np.mean(item_cer))),
           "broken": float(np.mean([bool(s["broken"]) for s in sm])) if sm else None,
           "voices_counted": float(np.mean(cnt["complete"])), "voices_counted_single": float(np.mean(cnt["single"])),
           "voices_all": float(np.mean(cnt["all_complete"])), "diversity_points_measured": 2 * float(np.mean(cnt["complete"])) / 10}
    out["night_total"] = out["measured_points"] + out["intelligibility"] + out["diversity_points_measured"]
    if texture:
        import sys
        sys.path.insert(0, str(paths.CTRL))
        from f5ctrl.stats import pause_texture
        out.update(pause_texture(res, K))
    return out


def table(rows: dict, keys=("night_total", "measured_points", "intelligibility", "diversity_points_measured", "share_pitch",
                            "share_timing", "share_morphology", "share_channel", "share_space", "cer_hi", "cer_ta",
                            "broken", "voices_counted", "voices_all", "pause_level_db", "breath_share", "onset_rise_db")) -> str:
    hdr = "| system | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1) + "\n"
    f = lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    return hdr + "".join(f"| {n} | " + " | ".join(f(r.get(k)) for k in keys) + " |\n" for n, r in rows.items())
