#!/usr/bin/env python
"""Extract the audio of every clip we use from the dataset parquets into data/audio/<clip_id>.flac, then verify it.

Clips: all ids of sample_20k.txt (sample_10k is a subset; held-out eval clips come from 20k minus 10k) plus the
round-1 dev clips (results/round1/zs_data/prompts.jsonl) that are not in sample_20k. Format: exactly what training
reads, 16 kHz mono 16-bit FLAC with the round-1 polyphase resampling (rime_grpo.train.data.extract_audio).

Verification (needed before the parquets may be deleted):
  every file exists, decodes, is mono 16 kHz with > 0 samples;
  --sample N random files are bit-identical (int16 samples) to a fresh decode from the parquet.

Run:  .venv/bin/python -I scripts/extract_all_audio.py [--workers 32] [--verify-sample 200] [--verify-only]
"""
import argparse
import io
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.train.data import AUDIO, dev_clip_ids, extract_audio  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402


def clip_ids() -> list[str]:
    s20 = [x.strip() for x in open(ROOT / "sample_20k.txt", encoding="utf-8") if x.strip()]
    extra = sorted(dev_clip_ids() - set(s20))
    return s20 + extra


def _check(cid: str) -> str | None:
    import soundfile as sf
    p = AUDIO / f"{cid}.flac"
    if not p.is_file():
        return f"{cid}: missing"
    try:
        info = sf.info(str(p))
        y, sr = sf.read(str(p), dtype="int16", always_2d=True)
    except Exception as e:  # noqa: BLE001
        return f"{cid}: unreadable ({e})"
    if sr != 16000 or y.shape[1] != 1 or y.shape[0] == 0 or info.subtype != "PCM_16":
        return f"{cid}: sr {sr}, channels {y.shape[1]}, samples {y.shape[0]}, {info.subtype}"
    return None


def _same_as_parquet(args) -> list[str]:
    rel, items = args
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    from rime_grpo.data.clips import DATASET, decode
    col = pq.read_table(DATASET / rel, columns=["audio_flac"]).column("audio_flac")
    bad = []
    for cid, row in items:
        buf = io.BytesIO()
        sf.write(buf, decode(col[row].as_py()), 16000, subtype="PCM_16", format="FLAC")
        buf.seek(0)
        ref, _ = sf.read(buf, dtype="int16")
        got, _ = sf.read(str(AUDIO / f"{cid}.flac"), dtype="int16")
        if ref.shape != got.shape or not np.array_equal(ref, got):
            bad.append(f"{cid}: differs from the parquet")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--verify-sample", type=int, default=200)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    ids = clip_ids()
    timer = PhaseTimer(ROOT / "runs" / "extract_all_audio", script="extract_all_audio")
    print(f"{len(ids)} clips ({len(ids) - 22000} round-1 dev clips outside sample_20k)", flush=True)
    if not a.verify_only:
        with timer.stage("extract") as st:
            info = extract_audio(ids, workers=a.workers)
            st.update(info)
        print("extract:", info, flush=True)
    with timer.stage("verify files") as st:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            bad = [x for x in ex.map(_check, ids, chunksize=64) if x]
        st.update(clips=len(ids), bad=len(bad))
    size = sum((AUDIO / f"{c}.flac").stat().st_size for c in ids if (AUDIO / f"{c}.flac").is_file())
    print(f"verify files: {len(ids) - len(bad)}/{len(ids)} ok, {size / 1e9:.2f} GB", flush=True)
    for x in bad[:20]:
        print("  ", x)
    if a.verify_sample:
        from rime_grpo.data.clips import load_index
        index = load_index()
        pick = random.Random(0).sample(ids, min(a.verify_sample, len(ids)))
        by_file: dict[str, list] = {}
        for c in pick:
            rel, row = index[c]
            by_file.setdefault(rel, []).append((c, row))
        with timer.stage("verify vs parquet") as st:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                diff = [x for xs in ex.map(_same_as_parquet, sorted(by_file.items())) for x in xs]
            st.update(clips=len(pick), differ=len(diff))
        print(f"verify vs parquet: {len(pick) - len(diff)}/{len(pick)} bit-identical", flush=True)
        for x in diff[:20]:
            print("  ", x)
        bad += diff
    out = {"clips": len(ids), "bad": len(bad), "bytes": size}
    (ROOT / "runs" / "extract_all_audio" / "result.json").write_text(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
