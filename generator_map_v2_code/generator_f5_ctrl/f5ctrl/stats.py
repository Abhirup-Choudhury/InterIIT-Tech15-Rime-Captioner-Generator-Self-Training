"""Per-group check shares (main venv): the share of the scorer's MEASURED checks met (not the judge's) for the groups
the DSP timeline and pitch steps target, from a results folder's checks table (samples k < K of the given items)."""
from pathlib import Path


def group_shares(res: Path, ids, K: int) -> dict:
    import pyarrow.parquet as pq
    ids = set(ids)
    t = pq.read_table(Path(res) / "checks.parquet", columns=["clip_id", "k", "item_type", "route", "met"]).to_pylist()
    acc = {}
    for r in t:
        if r["clip_id"] not in ids or r["k"] >= K or r["met"] is None or r["route"] == "judge":
            continue
        g = r["item_type"]
        a = acc.setdefault(g, [0, 0])
        a[0] += bool(r["met"])
        a[1] += 1
    return {f"share_{g}": round(a[0] / a[1], 3) for g, a in acc.items() if g in ("timing", "pitch", "channel", "source", "space")
            and a[1]}


def pause_texture(res: Path, K: int, workers: int = 32) -> dict:
    """What fills the pauses (main venv): for pauses >= 0.25 s between the scorer's speech segments (measurements.jsonl)
    the median level inside them relative to the clip's loud speech (p95 frame dB), the share of pause time holding a
    breath-like event (12-35 dB below loud speech), and the dB rise over the first 30 ms of the speech that follows.
    Real train_25k clips: -37..-51 dB, 0.09-0.30, 29-40 dB (generator_f5_ctrl, 30 Nov)."""
    import json
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np
    res = Path(res)
    jobs = []
    for line in open(res / "measurements.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["k"] < K:
            jobs.append((str(res.parent / r["clip_id"] / f"{r['k']}.wav"), r["analyse"].get("speech_segments_s")))
    with ProcessPoolExecutor(workers) as ex:
        out = [x for x in ex.map(_texture_one, jobs) if x]
    if not out:
        return {"pause_clips": 0}
    med = lambda k: round(float(np.median([x[k] for x in out if x[k] is not None])), 2)
    return {"pause_clips": len(out), "pause_level_db": med("level"), "breath_share": med("breath"), "onset_rise_db": med("rise")}


def _texture_one(args):
    import numpy as np
    import soundfile as sf
    from dsp.audio import frames_db
    path, segs = args
    if not segs or len(segs) < 2 or not Path(path).exists():
        return None
    y, sr = sf.read(path, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    t, db = frames_db(y, sr)
    loud = np.percentile(db, 95)
    lev, br, rise = [], [], []
    for (a0, a1), (b0, b1) in zip(segs[:-1], segs[1:]):
        if b0 - a1 < 0.25:
            continue
        m = (t >= a1 + 0.03) & (t < b0 - 0.03)
        if m.sum() < 5:
            continue
        rel = db[m] - loud
        lev.append(np.median(rel))
        br.append(np.mean((rel > -35) & (rel < -12)))
        i = int(b0 / 0.010)
        if 3 <= i < len(db) - 3:
            rise.append(db[i + 3] - db[i - 2])
    if not lev:
        return None
    return {"level": float(np.median(lev)), "breath": float(np.mean(br)), "rise": float(np.median(rise)) if rise else None}
