"""Stage prepare (F5 env, GPU): train_25k -> what training reads.

    generator_benchmark/envs/f5/bin/python -m f5desc.data --config configs/f5_v1.json

Per clip (24 kHz mono FLAC, the rate SPRING_F5 works at: no resampling):
  - log-mel (frames, 100) by SPRING_F5's own MelSpec, saved fp16 -> data/<name>/mel/<clip>.npy
  - the text through F5's text path (digits -> words in the language, its character split) -> vocabulary ids;
    characters missing from the vocabulary are counted (F5 maps them to its index 0)
  - the description (whole, never cut), its Flan-T5 token count, the syllable count, the true duration
  - the pooled Flan-T5 description state (for the duration predictor) -> data/<name>/pooled.npy (fp16)
Split: a fixed 2% of clips (sha256 of the clip id) is validation. Filters (each counted in prepare_stats.json):
  - frames < characters + 1 (F5 needs at least one frame per character): not trainable
  - longer than data.max_s (SPRING_F5 was trained on clips up to 30 s)
data.n (config) limits the clips for a smoke run; null = all 25,000. Resumable: existing mel files are reused."""
import argparse
import csv
import hashlib
import json
import time

import numpy as np

from . import f5base, paths


def out_dir(cfg: dict):
    return paths.CACHE / cfg["name"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    D = cfg["data"]
    import soundfile as sf
    import torch
    from .desc_encoder import DescEncoder
    from .duration import syllables
    dev = "cuda"
    od = out_dir(cfg)
    (od / "mel").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(paths.TRAIN / "manifest.csv", encoding="utf-8", newline="")))
    rows.sort(key=lambda r: hashlib.sha256(r["clip_id"].encode()).hexdigest())
    if D.get("n"):
        rows = rows[: int(D["n"])]
    cfm = f5base.load_cfm(dev, cfg["base_weights"])
    vmap, _ = f5base.vocab()
    enc = DescEncoder(dev)
    stats = {"listed": len(rows), "too_few_frames": 0, "too_long": 0, "kept": 0, "oov_chars": 0, "clips_with_oov": 0,
             "oov_top": {}, "desc_tokens_max": 0, "seconds": 0.0}
    out, pooled = [], []
    t0 = time.time()
    max_frames = int(D["max_s"] * f5base.FPS)
    batch = []

    def flush():
        st, mk = enc.encode([b["description"] for b in batch])
        p = enc.pooled(st, mk).float().cpu().numpy().astype(np.float16)
        for b, v in zip(batch, p):
            pooled.append(v)
            out.append(b)
        batch.clear()

    for i, r in enumerate(rows):
        lang = "hi" if r["language"] == "hindi" else "ta"
        chars = f5base.prep_text(r["text"], lang)
        bad = f5base.oov(chars, vmap)
        f = od / "mel" / f"{r['clip_id']}.npy"
        if f.exists():
            n = int(np.load(f, mmap_mode="r").shape[0])
        else:
            y, sr = sf.read(paths.TRAIN / r["audio_path"], dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            assert sr == f5base.SR, f"{r['clip_id']}: {sr} Hz"
            with torch.no_grad():
                mel = f5base.mel_of(cfm, torch.from_numpy(y)).cpu().numpy().astype(np.float16)
            n = mel.shape[0]
            if n <= max_frames and n >= len(chars) + 1:
                np.save(f, mel)
        if n < len(chars) + 1:
            stats["too_few_frames"] += 1
            continue
        if n > max_frames:
            stats["too_long"] += 1
            continue
        if bad:
            stats["oov_chars"] += len(bad)
            stats["clips_with_oov"] += 1
            for c in bad:
                stats["oov_top"][c] = stats["oov_top"].get(c, 0) + 1
        nt = enc.n_tokens(r["description"])
        stats["desc_tokens_max"] = max(stats["desc_tokens_max"], nt)
        split = "val" if int(hashlib.sha256(r["clip_id"].encode()).hexdigest(), 16) % 50 == 0 else "train"
        batch.append({"id": r["clip_id"], "lang": lang, "split": split, "frames": n, "seconds": float(r["duration_s"]),
                      "ids": [vmap.get(c, 0) for c in chars], "n_chars": len(chars), "n_syll": syllables(r["text"]),
                      "desc_tokens": nt, "description": r["description"], "text": r["text"]})
        stats["kept"] += 1
        stats["seconds"] += n / f5base.FPS
        if len(batch) >= 32:
            flush()
        if (i + 1) % 1000 == 0:
            print(f"[prepare] {i + 1}/{len(rows)} clips, {time.time() - t0:.0f} s", flush=True)
    if batch:
        flush()
    stats["hours"] = round(stats["seconds"] / 3600, 2)
    stats["oov_top"] = dict(sorted(stats["oov_top"].items(), key=lambda kv: -kv[1])[:20])
    stats["splits"] = {s: sum(r["split"] == s for r in out) for s in ("train", "val")}
    stats["wall_s"] = round(time.time() - t0)
    with open(od / "rows.jsonl", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(od / "pooled.npy", np.stack(pooled))
    (od / "prepare_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[prepare] {stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
