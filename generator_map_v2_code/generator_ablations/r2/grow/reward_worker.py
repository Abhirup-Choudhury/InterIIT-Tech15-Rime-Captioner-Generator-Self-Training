"""GROW-RL reward worker (MAIN venv, started by grow/train.py on the same GPU). Every number comes from the scorer's own
code: describe_clip.analyse (the measurements), relevance.checks.check (each DSP-routed claim of the clip's database
claims), IndicConformer (CER, broken), ECAPA (speaker embedding). No LLM judge, no disk caches (rollouts are unique).

Protocol (files, atomic writes): the trainer writes <jobs>/job_<u>.json = {"samples": [{key, wav, clip_id, group,
language}]}; the worker writes <jobs>/res_<u>.json = {"samples": [per-sample streams], "seconds"}; a file STOP ends it.

Per sample:
  dsp      share met of the decided DSP checks of the model-controlled types (pitch, timing, morphology, source)
  pitch    soft pitch closeness, mean over median_f0 / pitch_level / pitch_range checks: 1 inside the scorer's tolerance,
           falling linearly to 0 at twice the tolerance (median / level: 10 % ~ 1.65 st; range: 1.5 st); a range below
           floor x the target scores 0 (no monotone speech)
  cer, broken, lang_cer_cap (real-speech CER of the language + margin: the gate)
  pause_db the median level of pauses >= 0.25 s re loud speech (f5ctrl.stats' rule); dead = below dead_db
  emb      ECAPA embedding (for the group's voice-spread stream, computed by the trainer)
    venv/bin/python -m r2.grow.reward_worker --jobs DIR --workers 96"""
import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import paths

paths.setup_eval()
CONTROL = {"pitch", "timing", "morphology", "source"}
REAL_CER = {"hindi": 0.042, "tamil": 0.091, "hi": 0.042, "ta": 0.091}     # the real eval recordings (loss_breakdown.md)


def _nums(s):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", "" if s is None else str(s))]


def _band(err, tol):
    return max(0.0, min(1.0, 1.0 - (abs(err) - tol) / tol)) if abs(err) > tol else 1.0


def _measure(args):
    """worker process: (wav, text) -> analyse dict + pause texture."""
    wav, text = args
    from core import data
    from vendors import describe_clip
    y, sr = data.load_wav(wav)
    m = json.loads(json.dumps(describe_clip.analyse(y, sr, text), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return m, _pause_db(y, 16000, m.get("speech_segments_s"))


def _pause_db(y, sr, segs):
    try:
        from dsp.audio import frames_db
    except ImportError:
        return None
    if not segs or len(segs) < 2:
        return None
    t, db = frames_db(y, sr)
    loud = np.percentile(db, 95)
    lev = []
    for (a0, a1), (b0, b1) in zip(segs[:-1], segs[1:]):
        if b0 - a1 < 0.25:
            continue
        msk = (t >= a1 + 0.03) & (t < b0 - 0.03)
        if msk.sum() >= 5:
            lev.append(float(np.median(db[msk] - loud)))
    return float(np.median(lev)) if lev else None


def pitch_soft(results, floor):
    sc = []
    for r in results:
        if r.route != "dsp" or r.met is None:
            continue
        t, m = _nums(r.target), _nums(r.measured)
        if r.atomic_id in ("median_f0", "pitch_level"):
            tv = [x for x in t if x > 50]
            if tv and m and m[0] > 0:
                sc.append(_band(12 * math.log2(m[0] / tv[0]), 1.65))
        elif r.atomic_id == "pitch_range" and t and m:
            tgt = t[-1]
            sc.append(0.0 if m[0] < floor * tgt else _band(m[0] - tgt, 1.5))
    return float(np.mean(sc)) if sc else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--range-floor", type=float, default=0.6)
    ap.add_argument("--cer-margin", type=float, default=0.05)
    a = ap.parse_args()
    from core import data, settings
    from metrics.cer import cer, is_broken, transcribe
    from metrics.diversity import embed
    from relevance.checks import check
    from relevance.claims import flatten
    jobs = Path(a.jobs)
    con = data.connect()
    atoms_cache, text_cache = {}, {}
    pool = ProcessPoolExecutor(a.workers)
    print(f"[reward_worker] ready ({a.workers} CPU workers), watching {jobs}", flush=True)
    while not (jobs / "STOP").exists():
        todo = sorted(p for p in jobs.glob("job_*.json") if not (jobs / p.name.replace("job_", "res_")).exists())
        if not todo:
            time.sleep(0.2)
            continue
        jf = todo[0]
        t0 = time.time()
        job = json.loads(jf.read_text())
        ss = job["samples"]
        for s in ss:
            cid = s["clip_id"]
            if cid not in atoms_cache:
                it = data.load_item(con, cid)
                atoms_cache[cid] = flatten(it["claims_json"])
                text_cache[cid] = data.reference_text(it["transcript"])
        meas = list(pool.map(_measure, [(s["wav"], text_cache[s["clip_id"]]) for s in ss], chunksize=1))
        out = []
        for s, (m, pdb) in zip(ss, meas):
            y, _ = data.load_wav(s["wav"])
            lang = s["language"]
            hyp = transcribe(y, lang)
            c = cer(text_cache[s["clip_id"]], hyp)
            br = is_broken(c, m)
            res = [check(at, m) for at in atoms_cache[s["clip_id"]]]
            ctl = [r for r in res if r.route == "dsp" and r.item_type in CONTROL and r.met is not None]
            out.append({"key": s["key"], "group": s["group"], "language": lang,
                        "dsp": float(np.mean([r.met for r in ctl])) if ctl else None, "n_dsp": len(ctl),
                        "dsp_all": float(np.mean([r.met for r in res if r.route == "dsp" and r.met is not None] or [0])),
                        "pitch": pitch_soft(res, a.range_floor),
                        "cer": c, "broken": bool(br), "cer_cap": REAL_CER.get(lang, 0.1) + a.cer_margin,
                        "pause_db": pdb, "emb": [float(v) for v in embed(y)]})
        tmp = jobs / (jf.name.replace("job_", "res_") + ".tmp")
        tmp.write_text(json.dumps({"samples": out, "seconds": round(time.time() - t0, 2)}))
        tmp.replace(jobs / jf.name.replace("job_", "res_"))
    pool.shutdown()
    print("[reward_worker] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
