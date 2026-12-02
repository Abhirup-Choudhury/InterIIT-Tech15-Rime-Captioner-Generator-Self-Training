#!/usr/bin/env python3
"""A combined-loop checkpoint (loop/runs/<run>/ckpt/step_N) -> a merged, directly loadable generator checkpoint
(ema.pt + meta.json, the format of loop/runs/<run>/best/generator and of infer.py --ckpt).

ckpt/step_N/generator_train.pt holds only the generator's trainable tensors by name (LoRA A/B on the DiT, the
cross-attention + null token, the map layers), unmerged. This rebuilds the run's trainable Generator (same starting
checkpoint and LoRA rank/alpha as its config.resolved.yaml), restores those tensors exactly as the trainer's resume
does (loop/ckpt.py: _restore), checks the run's own stored weight checksum, and saves with Generator.save (LoRA merged).

    rime_grpo/.venv/bin/python repro/gen/merge_gen_ckpt.py --ckpt loop/runs/alt6k_v2/ckpt/step_000036 --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def merge(step_dir: Path, out: Path, device: str = "cuda") -> dict:
    sys.path.insert(0, str(REPO))
    from repro.lib.gen_bundle import setup_paths
    setup_paths()
    import torch
    import yaml
    if str(REPO / "loop") not in sys.path:
        sys.path.insert(0, str(REPO / "loop"))          # the loop's modules import each other by bare name
    import ckpt as CK
    from generator import Generator

    step_dir, out = Path(step_dir).resolve(), Path(out).resolve()
    run_dir = step_dir.parent.parent
    cfg = yaml.safe_load(open(run_dir / "config.resolved.yaml"))
    Gn = cfg["generator"]
    state = json.load(open(step_dir / "state.json"))
    gen = Generator(device, ckpt=REPO / Gn["ckpt"], nfe=32, w=Gn["w"], uncond_map=Gn["uncond_map"],
                    rescale=Gn["rescale"], lora_r=Gn["lora_r"], lora_alpha=Gn["lora_alpha"], lr_lora=Gn["lr_lora"],
                    lr_new=Gn["lr_new"], trainable=True)
    saved = torch.load(step_dir / "generator_train.pt", map_location="cpu")
    CK._restore(CK._gen_named(gen), saved, "generator", step_dir)
    have = gen.checksum()
    want = (state.get("checksums") or [None, None])[1]
    ok = want is None or abs(have - want) <= 1e-6 * max(1.0, abs(want))
    if not ok:
        raise RuntimeError(f"{step_dir}: generator checksum {have} != the run's stored {want}")
    extra = {"run": run_dir.name, "ckpt_step": state.get("step"), "generator_updates": state.get("p2_done"),
             "captioner_updates": state.get("p1_done"), "source": str(step_dir.relative_to(REPO)),
             "merged_by": "repro/gen/merge_gen_ckpt.py", "checksum": have, "checksum_matches_run": want is not None}
    gen.save(out, extra)
    del gen
    torch.cuda.empty_cache()
    return extra


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="loop/runs/<run>/ckpt/step_N")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    print(json.dumps(merge(Path(a.ckpt), Path(a.out), a.device), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
