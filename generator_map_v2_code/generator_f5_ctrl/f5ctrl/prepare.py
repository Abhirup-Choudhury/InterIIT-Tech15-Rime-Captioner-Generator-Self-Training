"""Stage maps (main venv, CPU, ~10 min for 25k clips): the training maps and pitch tracks.

    venv/bin/python -m f5ctrl.prepare --config configs/ctrl_v1.json

For every clip generator_f5 prepared (its rows.jsonl: train + validation split, the mel cache this training reads):
  1. the map from the clip's OWN description (maps.claims_of -> maps.build, n = the clip's mel frames)
  2. the clip's audio measured as the scorer measures it (dsp.audio.measure = describe_clip.analyse): speech segments
  3. Praat's pitch track at the mel frame times (semitones re 100 Hz, nan where unvoiced): the PitchNet target and the
     verification's pitch
  4. maps.verify: every part of the map that disagrees with 2 / 3 set to unknown (counted per kind)
  5. version 2 (config maps.version): breaths detected in every known pause (maps.breath_mark), and the share of real
     pauses holding a breath by pause length -> the inference rule (maps.json "inference_opts": breaths are drawn in
     pauses of at least the shortest length where most real pauses hold one, with the typical length and placement)
-> data/<name>/map/<clip>.npy (fp16, (frames, C)), data/<name>/f0/<clip>.npy (fp16), data/<name>/rows.jsonl,
   runs/<name>/maps.json (coverage before / after verification). Resumable: clips with both files are skipped (their
   stats are recomputed from the saved files is NOT done: a resumed run reports only the clips it processed)."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import paths

HOP, SR = 256, 24000


def _f0_track(y: np.ndarray, sr: int, n: int) -> np.ndarray:
    import parselmouth
    p = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr).to_pitch(time_step=HOP / SR, pitch_floor=60.0,
                                                                                pitch_ceiling=600.0)
    hz = p.selected_array["frequency"]
    xs = p.xs()
    t = np.arange(n) * HOP / SR
    idx = np.clip(np.searchsorted(xs, t), 0, len(xs) - 1) if len(xs) else np.zeros(n, int)
    out = np.full(n, np.nan, np.float32)
    if len(xs):
        v = hz[idx]
        ok = (v > 0) & (np.abs(xs[idx] - t) <= HOP / SR)
        out[ok] = 12 * np.log2(v[ok] / 100.0)
    return out


def job(args) -> dict:
    rid, audio, description, n, out_dir, version = args
    paths.setup()
    import soundfile as sf
    from dsp.audio import measure
    from f5ctrl import maps
    try:
        y, sr = sf.read(audio, dtype="float32")
        y = y.mean(axis=1) if y.ndim > 1 else y
        raw = maps.build(maps.claims_of(description), n, version, {"breath_min_s": 1e9})   # training: no drawn breaths
        meas = measure(y, sr, "")
        speech = maps.speech_frames(meas.get("speech_segments_s"), n)
        f0 = _f0_track(y, sr, n)
        m, st = maps.verify(raw, speech, f0)
        recs = []
        if version >= 2:
            from dsp.audio import frames_db
            t, db = frames_db(y, sr)
            rel = np.interp(np.arange(n) * HOP / SR, t, db) - np.percentile(db, 95)
            recs = maps.breath_mark(m, rel, f0)
        np.save(out_dir / "map" / f"{rid}.npy", m.astype(np.float16))
        np.save(out_dir / "f0" / f"{rid}.npy", f0.astype(np.float16))
        G = maps.groups(version)
        cov_raw = {g: bool(np.any(raw[:, ix] != 0)) for g, ix in G.items()}
        cov = {g: bool(np.any(m[:, ix] != 0)) for g, ix in G.items()}
        return {"id": rid, "ok": True, "verify": st, "coverage_raw": cov_raw, "coverage": cov, "breaths": recs}
    except Exception as e:                              # counted and reported, the clip is left out of training
        return {"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    paths.setup()
    import sys
    sys.path.insert(0, str(paths.REPO / "generator_methods"))
    from f5desc import paths as FP
    from methods import paths as MP
    MP.setup()                                          # generator_dsp / generator_eval for the scorer's measure
    src_rows = [json.loads(l) for l in open(FP.CACHE / cfg["f5_run"] / "rows.jsonl", encoding="utf-8")]
    n_lim = cfg["maps"].get("n")
    if n_lim:                                           # a limited run keeps some validation clips too
        n_lim = int(n_lim)
        src_rows = [r for r in src_rows if r["split"] == "train"][:n_lim] + \
            [r for r in src_rows if r["split"] == "val"][:max(4, n_lim // 10)]
    od = paths.data_dir(cfg)
    (od / "map").mkdir(parents=True, exist_ok=True)
    (od / "f0").mkdir(parents=True, exist_ok=True)
    version = int(cfg["maps"].get("version", 1))
    jobs = [(r["id"], str(FP.TRAIN / "audio" / f"{r['id']}.flac"), r["description"], int(r["frames"]), od, version)
            for r in src_rows if not ((od / "map" / f"{r['id']}.npy").exists() and (od / "f0" / f"{r['id']}.npy").exists())]
    print(f"[maps] {len(src_rows)} clips, {len(jobs)} to process, {cfg['maps'].get('workers', 64)} workers", flush=True)
    t0, res = time.time(), []
    with ProcessPoolExecutor(int(cfg["maps"].get("workers", 64))) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=8), 1):
            res.append(r)
            if i % 2000 == 0 or i == len(jobs):
                print(f"[maps] {i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    bad = {r["id"]: r["error"] for r in res if not r["ok"]}
    ok_ids = {r["id"] for r in res if r["ok"]} | {r["id"] for r in src_rows if r["id"] not in {j[0] for j in jobs}}
    rows = [{"id": r["id"], "split": r["split"], "frames": r["frames"]} for r in src_rows if r["id"] in ok_ids]
    with open(od / "rows.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    good = [r for r in res if r["ok"]]
    vsum = {}
    for r in good:
        for k, v in r["verify"].items():
            vsum[k] = vsum.get(k, 0) + v
    from f5ctrl import maps
    cov = {g: {"stated": round(float(np.mean([r["coverage_raw"][g] for r in good])), 3) if good else None,
               "kept_after_verification": round(float(np.mean([r["coverage"][g] for r in good])), 3) if good else None}
           for g in maps.groups(version)}
    breath = None
    if version >= 2:
        recs = [b for r in good for b in r["breaths"]]
        edges = [0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 99]
        by_len = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [b for b in recs if lo <= b["pause_s"] < hi]
            by_len.append({"pause_s": f"{lo}-{hi if hi < 99 else ''}", "pauses": len(sel),
                           "share_with_breath": round(float(np.mean([b["breath"] for b in sel])), 3) if sel else None})
        withb = [b for b in recs if b["breath"]]
        mins = [float(x["pause_s"].split("-")[0]) for x in by_len if x["share_with_breath"] is not None and x["share_with_breath"] >= 0.5]
        opts = {"breath_min_s": min(mins) if mins else 99.0,
                "breath_len_s": round(float(np.median([b["breath_s"] for b in withb])), 3) if withb else 0.3,
                "breath_end_gap_s": round(float(np.median([b["end_gap_s"] for b in withb])), 3) if withb else 0.05}
        breath = {"pauses": len(recs), "share_with_breath": round(float(np.mean([b["breath"] for b in recs])), 3) if recs else None,
                  "by_pause_length": by_len, "inference_opts": opts}
    rep = {"clips": len(src_rows), "processed": len(res), "failed": len(bad), "failed_examples": dict(list(bad.items())[:5]),
           "rows_for_training": len(rows), "share_of_clips_with_each_group": cov, "verification_counts": vsum,
           "map_version": version, "channels": maps.channels(version), "breaths": breath,
           "inference_opts": (breath or {}).get("inference_opts"),
           "seconds": round(time.time() - t0)}
    rd = paths.RUNS / cfg["name"]
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "maps.json").write_text(json.dumps(rep, indent=1))
    print(f"[maps] {json.dumps(rep)[:1500]}", flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
