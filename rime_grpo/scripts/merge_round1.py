#!/usr/bin/env python
"""Rebuild the round-1 captioner: merge the round-1 LoRA adapter into MOSS-Audio-8B-Instruct -> models/moss_round1.

The merge is done on the weight files directly, with the formula the round-1 merge verified as exact
(results/round1/zs_code/merge_lora.py):   W <- bf16( float32(W) + (alpha / r) * B @ A )   one rounding, on CPU.
No model class is needed, only torch + safetensors. The shard layout and tensor names of the base are kept.

Checks:
  - the adapter files match results/round1/round1_manifest.json (sha256)
  - every LoRA pair maps to exactly one base tensor, and every merged tensor actually changes
  - every output file is compared with the manifest's checkpoint_sha256: a match means the result is byte-identical
    to the checkpoint that produced the round-1 scores

Run:  .venv/bin/python scripts/merge_round1.py [--adapter models/round1_lora/best] [--out models/moss_round1]
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

WEIGHTS = re.compile(r"(\.safetensors|\.bin|\.pt|\.pth|\.safetensors\.index\.json|\.bin\.index\.json)$")
PREFIX = "base_model.model."


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "models" / "moss-audio-8b-instruct"))
    ap.add_argument("--adapter", default=str(ROOT / "models" / "round1_lora" / "best"))
    ap.add_argument("--out", default=str(ROOT / "models" / "moss_round1"))
    ap.add_argument("--manifest", default=str(ROOT / "results" / "round1" / "round1_manifest.json"))
    a = ap.parse_args()
    base, adir, out = Path(a.base), Path(a.adapter), Path(a.out)
    manifest = json.load(open(a.manifest, encoding="utf-8"))
    timer = PhaseTimer(ROOT / "runs" / "merge_round1", script="merge_round1", gpus=0)
    info = {"base": str(base), "adapter": str(adir), "out": str(out), "torch": torch.__version__}

    # 1) the adapter: plain LoRA, and the same files round 1 used
    cfg = json.load(open(adir / "adapter_config.json", encoding="utf-8"))
    assert cfg.get("peft_type") == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora")
    assert not cfg.get("modules_to_save") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern")
    assert cfg.get("bias", "none") == "none" and not cfg.get("fan_in_fan_out")
    scale = cfg["lora_alpha"] / cfg["r"]
    want_adapter = manifest["training"]["adapter_sha256"]
    got_adapter = {p.name: sha256(p) for p in sorted(adir.iterdir()) if p.is_file()}
    info["adapter_sha256_match"] = got_adapter == want_adapter
    assert info["adapter_sha256_match"], f"adapter differs from the round-1 manifest: {got_adapter}"

    with safe_open(str(adir / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
        mods = sorted(k[len(PREFIX):k.index(".lora_A.")] for k in keys if ".lora_A." in k)
        mods_b = sorted(k[len(PREFIX):k.index(".lora_B.")] for k in keys if ".lora_B." in k)
        assert mods and mods == mods_b and len(keys) == 2 * len(mods), "unexpected adapter tensors"
        lora = {m: (f.get_tensor(f"{PREFIX}{m}.lora_A.weight").float(),
                    f.get_tensor(f"{PREFIX}{m}.lora_B.weight").float()) for m in mods}
    assert len(mods) == manifest["training"]["merged_modules"], f"{len(mods)} LoRA modules, manifest says " \
                                                                 f"{manifest['training']['merged_modules']}"
    weight_map = json.load(open(base / "model.safetensors.index.json", encoding="utf-8"))["weight_map"]
    target = {f"{m}.weight": m for m in mods}
    missing = [t for t in target if t not in weight_map]
    assert not missing, f"LoRA targets not in the base checkpoint: {missing[:5]}"
    groups = {}
    for m in mods:
        groups[m.split(".")[0]] = groups.get(m.split(".")[0], 0) + 1
    print(f"adapter: LoRA r={cfg['r']} alpha={cfg['lora_alpha']} (scale {scale:g}), {len(mods)} modules {groups}; "
          f"sha256 matches the round-1 manifest", flush=True)

    # 2) merge shard by shard
    need = sum(p.stat().st_size for p in base.iterdir() if p.is_file()) * 1.05
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    assert free > need, f"{free / 1e9:.1f} GB free, the merged checkpoint needs {need / 1e9:.1f} GB"
    want_ckpt = manifest["checkpoint_sha256"]
    shards = sorted({v for v in weight_map.values()})
    merged, sha_match, changed_frac = 0, {}, []
    for shard in shards:
        with timer.stage(f"merge {shard}") as st:
            with safe_open(str(base / shard), "pt") as f:
                meta = f.metadata()
            tensors = load_file(str(base / shard))
            n_here = 0
            for name in list(tensors):
                if name not in target:
                    continue
                A, B = lora[target[name]]
                w = tensors[name]
                assert w.dtype == torch.bfloat16 and w.shape == (B.shape[0], A.shape[1]), \
                    f"{name}: {w.dtype} {tuple(w.shape)} vs LoRA {tuple(B.shape)} x {tuple(A.shape)}"
                new = (w.float() + (B @ A) * scale).to(torch.bfloat16)
                changed_frac.append(float((new != w).float().mean()))
                tensors[name] = new
                n_here += 1
            save_file(tensors, str(out / shard), metadata=meta)
            del tensors
            got = sha256(out / shard)
            sha_match[shard] = got == want_ckpt.get(shard)
            merged += n_here
            st.update({"merged_tensors": n_here, "sha256": got, "sha256_matches_round1": sha_match[shard]})
            print(f"  {shard}: merged {n_here} tensors, sha256 {'MATCHES' if sha_match[shard] else 'differs from'} "
                  f"the round-1 checkpoint", flush=True)
    assert merged == len(mods), f"merged {merged} tensors, expected {len(mods)}"
    assert min(changed_frac) > 0, "a merged tensor did not change at all"

    # 3) the non-weight files, as round 1 copied them
    copied = []
    for p in sorted(base.iterdir()):
        if p.is_file() and not WEIGHTS.search(p.name):
            shutil.copy2(p, out / p.name)
            copied.append(p.name)
    shutil.copy2(base / "model.safetensors.index.json", out / "model.safetensors.index.json")
    for name, want in want_ckpt.items():
        if name not in sha_match:
            sha_match[name] = (out / name).is_file() and sha256(out / name) == want

    info.update({"adapter_config": {k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules")},
                 "merged_modules": merged, "module_groups": groups,
                 "changed_fraction_min_mean": [round(min(changed_frac), 4), round(sum(changed_frac) / len(changed_frac), 4)],
                 "copied_from_base": copied, "sha256_matches_round1": sha_match,
                 "byte_identical_to_round1": all(sha_match.values()),
                 "gb": round(sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / 1e9, 2)})
    json.dump(info, open(out / "merge_info.json", "w", encoding="utf-8"), indent=1)
    bad = sorted(k for k, v in sha_match.items() if not v)
    print(f"merged {merged} modules -> {out} ({info['gb']} GB)")
    print("byte-identical to the round-1 checkpoint: " + ("YES (all %d files)" % len(sha_match) if not bad
                                                           else f"NO, differing files: {bad}"))


if __name__ == "__main__":
    main()
