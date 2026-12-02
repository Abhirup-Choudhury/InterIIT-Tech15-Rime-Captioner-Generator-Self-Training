#!/usr/bin/env python3
"""Make a release bundle (repro/lib/gen_bundle.py format) from a generator checkpoint folder.

    rime_grpo/.venv/bin/python repro/gen/build_bundle.py \
        --src generator_map_v2_code/generator_f5_ctrl/checkpoints/ctrl_v2/b/final \
        --name generator_g1_mapv2 --card repro/gen/cards/generator_g1_mapv2.json [--out-root release]

--src: an ema.pt + meta.json folder (map-v2 checkpoint, loop best/generator, a merged loop step) or a loop
ckpt/step_N folder (merged first with repro/gen/merge_gen_ckpt.py). --card: a JSON file with the model's description
and lineage; source path, hashes, load recipe and public dependencies are added to it. Large files are hard-linked
when source and release share a file system (identical bytes, no extra disk), else copied.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from repro.lib.gen_bundle import DEFAULT_DUR, F5_BASE_META, MARKER, PUBLIC_DEPS, kind, sha256  # noqa: E402


def place(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--card", required=True, help="JSON file: description + lineage of the model")
    ap.add_argument("--out-root", default=str(REPO / "release"))
    ap.add_argument("--duration", default=str(DEFAULT_DUR))
    a = ap.parse_args()
    src = Path(a.src).resolve()
    if kind(src) == "loop_step":
        from repro.gen.merge_gen_ckpt import merge
        merged = Path(a.out_root) / "_work" / f"{a.name}_merged"
        merge(src, merged)
        src_ckpt = merged
    elif kind(src) == "ckpt":
        src_ckpt = src
    else:
        raise SystemExit(f"{src} is already a bundle")
    out = Path(a.out_root) / a.name
    if out.exists():
        shutil.rmtree(out)
    (out / MARKER).mkdir(parents=True)
    place(src_ckpt / "ema.pt", out / "ema.pt")
    meta = json.loads((src_ckpt / "meta.json").read_text())
    meta["f5_ckpt_original"] = meta.get("f5_ckpt")
    meta["f5_ckpt"] = MARKER
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    shutil.copy2(F5_BASE_META / "meta.json", out / MARKER / "meta.json")
    place(Path(a.duration), out / "duration.pt")
    card = json.loads(Path(a.card).read_text())
    card.update({
        "bundle_format": "repro/lib/gen_bundle.py v1",
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        # never an absolute path in a published card: relative to the repository (as given, before symlinks are
        # followed), else the last four path parts (e.g. generator_f5_ctrl/checkpoints/ctrl_v2/b/final -> ctrl_v2/b/final)
        "source_checkpoint": (str(Path(a.src).absolute().relative_to(REPO)) if Path(a.src).absolute().is_relative_to(REPO)
                              else "/".join(src.parts[-4:])),
        "load": "from repro.lib.gen_bundle import load; g, _ = load('<this folder>', 'cuda'); "
                "g.generate(text, description, 'hi'|'ta', k=10, seed=0)  (NFE 32, CFG 2, rescale 0.7) -> 24 kHz; "
                "then the DSP stage repro/gen/dsp_stage.py",
        "public_dependencies": [{"path": p, "hf_repo": r, "revision": v, "use": u} for p, r, v, u in PUBLIC_DEPS],
        "loop_meta": meta.get("loop"),
    })
    (out / "MODEL_CARD.json").write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n")
    files = ["ema.pt", "meta.json", f"{MARKER}/meta.json", "duration.pt", "MODEL_CARD.json"]
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files))
    print(json.dumps({"bundle": str(out), "files": files, "ema_sha256": sha256(out / "ema.pt")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
