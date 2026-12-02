"""Generate the audio of ONE model: for every item and every sample index k, write <out_dir>/<item_id>/<k>.wav.

    python -m bench.worker --model svara --items runs/x/items.json --k 10 --out-dir runs/x/svara

Safe to stop and restart: a sample that already exists is skipped. A sample that keeps failing gets a 1 s silent placeholder
(plus <k>.failed with the error), so that every item has K files and the evaluator can run; the evaluator scores the placeholder
as a broken sample. Run by run_benchmark.py in the model's own environment; can also be run by hand."""
import argparse
import faulthandler
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

from .textutil import seed_for

MIN_SR = 24000          # the evaluator rejects anything below this
MIN_SECONDS = 0.2       # shorter than this counts as "no audio"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_24k_plus(y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    if sr >= MIN_SR:
        return y, sr
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(MIN_SR, sr)
    return resample_poly(y, MIN_SR // g, sr // g).astype(np.float32), MIN_SR


def check_audio(y: np.ndarray, sr: int) -> None:
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("empty or non-finite audio")
    if y.size / sr < MIN_SECONDS:
        raise ValueError(f"audio too short ({y.size / sr:.2f} s)")
    if float(np.max(np.abs(y))) < 1e-4:
        raise ValueError("silent audio")


def write_wav(path: Path, y: np.ndarray, sr: int) -> None:
    tmp = path.with_suffix(".part")
    sf.write(str(tmp), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16", format="WAV")
    os.replace(tmp, path)                                   # atomic: a half-written file never looks finished


def done(path: Path) -> bool:
    try:
        return path.exists() and sf.info(str(path)).frames > 0
    except Exception:
        return False


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout("sample timed out")


def gpu_note() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"{torch.cuda.get_device_name(0)}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB allocated"
    except Exception:
        pass
    return "no GPU"


def cleanup_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True, help="json list of {item_id, language, lang, text, description}")
    ap.add_argument("--k", type=int, required=True, help="samples per item")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attempts", type=int, default=2, help="tries per sample before a placeholder is written")
    ap.add_argument("--sample-timeout", type=int, default=600, help="seconds; 0 = none")
    ap.add_argument("--retry-failed", action="store_true", help="regenerate samples that have a .failed marker")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th item starting at i (several processes share one model's work)")
    a = ap.parse_args(argv)
    shard, n_shards = (int(x) for x in a.shard.split("/"))
    faulthandler.enable()
    from . import adapters
    items, out = json.loads(Path(a.items).read_text(encoding="utf-8")), Path(a.out_dir)
    items = items[shard::n_shards]
    sfx = f".shard{shard}" if n_shards > 1 else ""
    out.mkdir(parents=True, exist_ok=True)
    total = len(items) * a.k
    log(f"worker: shard={a.shard} model={a.model}  items={len(items)}  k={a.k}  samples={total}  out={out}")
    log(f"python {sys.version.split()[0]}  pid {os.getpid()}")

    # nothing to do? Then do not load the model at all (loading takes seconds to a minute and holds the GPU)
    def needs_work(it, k):
        d = out / it["item_id"]
        return not done(d / f"{k}.wav") or ((d / f"{k}.failed").exists() and a.retry_failed)
    missing = sum(needs_work(it, k) for it in items for k in range(a.k))
    log(f"files check: {total - missing}/{total} samples already on disk, {missing} to generate")
    if missing == 0:
        log(f"all {total} samples are there: the model is NOT loaded")
        rep = dict(model=a.model, items=len(items), k=a.k, expected=total, ok=0, skipped=total, failed=0, audio_s=0.0, gen_s=0.0, n=total,
                   rtf=None, wall_s=0.0, gpu="not used", finished=time.strftime("%Y-%m-%dT%H:%M:%S"), shard=a.shard,
                   placeholders=sum(1 for _ in out.glob("*/*.failed")))
        old_rep = out / f"generation_report{sfx}.json"
        if not old_rep.exists():                                   # keep the real timing of the run that did the work
            old_rep.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        return 0

    t0 = time.time()
    adapter = adapters.get(a.model)
    log(f"loading {a.model} ...")
    adapter.load()
    log(f"loaded in {time.time() - t0:.1f} s  ({gpu_note()})  uses_description={adapter.uses_description}"
        + (f"  note: {adapter.note}" if adapter.note else ""))

    st = dict(ok=0, skipped=0, failed=0, audio_s=0.0, gen_s=0.0, n=0)
    failures = []
    fail_log = out / f"failures{sfx}.jsonl"
    if a.sample_timeout:
        signal.signal(signal.SIGALRM, _alarm)
    start, n_done = time.time(), 0
    try:
        for i, it in enumerate(items, 1):
            d = out / it["item_id"]
            d.mkdir(exist_ok=True)
            todo = [k for k in range(a.k) if not (done(d / f"{k}.wav") and not ((d / f"{k}.failed").exists() and a.retry_failed))]
            if adapter.batched and len(todo) >= 2:
                # all missing samples of this item in ONE generate call; whatever fails here falls through to the one-by-one loop below
                t1 = time.time()
                try:
                    if a.sample_timeout:
                        signal.alarm(a.sample_timeout * 2)
                    res = adapter.synth_batch(it["text"], it["description"], it["lang"], todo, seed_for(a.model, it["item_id"], 0, a.seed), it["item_id"])
                    signal.alarm(0)
                    got = 0
                    for k, r in zip(todo, res):
                        try:
                            if isinstance(r, Exception):
                                raise r
                            y, sr = to_24k_plus(np.asarray(r[0], dtype=np.float32).squeeze(), int(r[1]))
                            check_audio(y, sr)
                            (d / f"{k}.failed").unlink(missing_ok=True)
                            write_wav(d / f"{k}.wav", y, sr)
                            st["ok"] += 1; st["audio_s"] += y.size / sr; got += 1
                        except Exception as e:
                            log(f"  ! batch row k={k} of {it['item_id']} unusable ({type(e).__name__}: {str(e)[:120]}); will retry alone")
                    st["gen_s"] += time.time() - t1
                    st["skipped"] -= got                    # the loop below meets these files and counts them as skipped
                    log(f"[batch | item {i}/{len(items)} {it['lang']}] {it['item_id'][:36]}  {got}/{len(todo)} samples in one call, {time.time() - t1:5.1f} s")
                except Exception as e:
                    signal.alarm(0)
                    log(f"  ! batch failed for {it['item_id']}: {type(e).__name__}: {str(e)[:200]}; falling back to one-by-one")
                    cleanup_gpu()
            for k in range(a.k):
                n_done += 1
                path, marker = d / f"{k}.wav", d / f"{k}.failed"
                if done(path) and not (marker.exists() and a.retry_failed):
                    st["skipped"] += 1
                    continue
                marker.unlink(missing_ok=True)
                err, t1 = None, time.time()
                for attempt in range(a.attempts):
                    seed = seed_for(a.model, it["item_id"], k, a.seed) + 1000003 * attempt
                    try:
                        if a.sample_timeout:
                            signal.alarm(a.sample_timeout)
                        y, sr = adapter.synth(it["text"], it["description"], it["lang"], k, seed, it["item_id"])
                        signal.alarm(0)
                        y, sr = to_24k_plus(np.asarray(y, dtype=np.float32).squeeze(), int(sr))
                        check_audio(y, sr)
                        write_wav(path, y, sr)
                        err = None
                        break
                    except Exception as e:
                        signal.alarm(0)
                        err = f"{type(e).__name__}: {str(e)[:300]}"
                        failures.append({"item_id": it["item_id"], "k": k, "attempt": attempt + 1, "error": err,
                                         "traceback": traceback.format_exc()})
                        with open(fail_log, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(failures[-1], ensure_ascii=False) + "\n")
                        log(f"  ! attempt {attempt + 1}/{a.attempts} failed for {it['item_id']} k={k}: {err}")
                        cleanup_gpu()
                dt = time.time() - t1
                if err is None:
                    dur = sf.info(str(path)).duration
                    st["ok"] += 1
                    st["audio_s"] += dur
                    st["gen_s"] += dt
                    tag = f"ok  {dur:5.2f} s audio in {dt:5.1f} s (RTF {dt / dur:.2f})"
                else:
                    write_wav(path, np.zeros(MIN_SR, np.float32), MIN_SR)             # 1 s of silence, scored as broken
                    marker.write_text(json.dumps({"error": err}), encoding="utf-8")
                    st["failed"] += 1
                    tag = f"FAILED -> placeholder ({err})"
                eta = (time.time() - start) / max(n_done - st["skipped"], 1) * (total - n_done)
                log(f"[{n_done}/{total} | item {i}/{len(items)} {it['lang']} | k={k + 1}/{a.k}] {it['item_id'][:36]}  {tag}   ETA {eta / 60:.1f} min")
    except KeyboardInterrupt:
        log("interrupted: progress is kept, run again to continue")
        return 130
    finally:
        adapter.close()
    st["n"] = st["ok"] + st["skipped"] + st["failed"]
    rep = dict(model=a.model, items=len(items), k=a.k, expected=total, **st,
               rtf=round(st["gen_s"] / st["audio_s"], 3) if st["audio_s"] else None,
               wall_s=round(time.time() - t0, 1), load_s=None, gpu=gpu_note(), finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
               placeholders=sum(1 for _ in out.glob("*/*.failed")), shard=a.shard)
    (out / f"generation_report{sfx}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"finished {a.model}: {st['ok']} generated, {st['skipped']} already there, {st['failed']} failed (placeholders: {rep['placeholders']}), "
        f"wall {rep['wall_s']} s, RTF {rep['rtf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
