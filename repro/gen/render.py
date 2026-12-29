#!/usr/bin/env python3
"""Render the eval items with one generator: <out>/<item_id>/<k>.wav (24 kHz), k = 0..K-1.

The generator is any form repro/lib/gen_bundle.py accepts (release bundle, ema.pt+meta.json checkpoint, loop
ckpt/step_N). Sampling = infer.py's shipped settings (NFE 32, CFG w=2, map in the unconditional branch, rescale 0.7),
fp32 (no TF32). Seeds are fixed: item seed = int(sha256(item_id)[:8], 16) % 2**31, sample k uses seed + k
(infer.MapV2Generator), so every generator renders each item from the same noise. Items already complete are kept
(resume). Writes <out>/render_info.json (generator, seeds, settings, time).

    CUDA_VISIBLE_DEVICES=1 rime_grpo/.venv/bin/python repro/gen/render.py --generator release/generator_g1_mapv2 \
        --items items.jsonl --out OUT/raw --k 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LANG = {"hindi": "hi", "tamil": "ta", "hi": "hi", "ta": "ta"}


def item_seed(item_id: str, seed: int = 0) -> int:
    """Seed of sample 0 of an item (sample k uses + k). --seed 0 = the frozen rule int(sha256(item_id)[:8], 16) % 2**31."""
    return (int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) + seed) % (2 ** 31)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0, help="added to every item seed; 0 = the frozen seeds")
    ap.add_argument("--workdir", default="", help="where a loop ckpt/step_N is merged (default: a temp folder)")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    import soundfile as sf
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from repro.lib.gen_bundle import load

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    todo = [i for i in items if not all((out / i["item_id"] / f"{k}.wav").is_file() for k in range(a.k))]
    t0 = time.time()
    info = {"generator": str(Path(a.generator).resolve()), "items": a.items,
            "items_sha256": hashlib.sha256(Path(a.items).read_bytes()).hexdigest(), "k": a.k,
            "seed": a.seed, "seeds": {i["item_id"]: item_seed(i["item_id"], a.seed) for i in items}, "tf32": False}
    if todo:
        g, ginfo = load(a.generator, "cuda", nfe=a.nfe, workdir=Path(a.workdir) if a.workdir else None)
        info["load"] = ginfo
        for n, it in enumerate(todo, 1):
            wavs = g.generate(it["text"], it["description"], LANG[it["language"]], k=a.k, seed=item_seed(it["item_id"], a.seed))
            d = out / it["item_id"]
            d.mkdir(exist_ok=True)
            for k, w in enumerate(wavs):
                sf.write(str(d / f"{k}.wav"), w, 24000)
            if n % 8 == 0 or n == len(todo):
                print(f"[render] {n}/{len(todo)} items ({time.time() - t0:.0f} s)", flush=True)
        info["counts"] = g.counts
    info["seconds"] = round(time.time() - t0, 1)
    info["rendered_now"] = len(todo)
    prev = out / "render_info.json"
    if prev.is_file() and not todo:
        return 0
    prev.write_text(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
