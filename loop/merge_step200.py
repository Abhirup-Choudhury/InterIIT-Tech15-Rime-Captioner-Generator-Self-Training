#!/usr/bin/env python
"""Build the captioner starting point C0 = moss_round1 (MOSS-Audio-8B + round-1 LoRA, merged) + run6k GRPO step-200 LoRA.

Same merge rule as rime_grpo/scripts/merge_round1.py:   W <- bf16( float32(W) + (alpha / r) * B @ A ),   on CPU,
shard by shard, keeping the base's shard layout and tensor names. moss_round1 is read only.

    rime_grpo/.venv/bin/python loop/merge_step200.py
      [--base rime_grpo/models/moss_round1] [--adapter models/grpo_run6k_step200] [--out models/moss_r1_grpo200]

Writes <out>/merge_info.json with the sha256 of the adapter and of every output file.
"""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = re.compile(r"(\.safetensors|\.bin|\.pt|\.pth|\.safetensors\.index\.json|\.bin\.index\.json)$")
PREFIX = "base_model.model."


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "rime_grpo" / "models" / "moss_round1"))
    ap.add_argument("--adapter", default=str(ROOT / "models" / "grpo_run6k_step200"))
    ap.add_argument("--out", default=str(ROOT / "models" / "moss_r1_grpo200"))
    ap.add_argument("--what", default="moss_round1 (MOSS-Audio-8B-Instruct + round-1 LoRA, merged) + run6k GRPO "
                    "adapter_step200, merged")
    ap.add_argument("--allow-unchanged", action="store_true",
                    help="accept tensors whose update is below bf16 resolution (tiny adapters)")
    a = ap.parse_args()
    base, adir, out = Path(a.base).resolve(), Path(a.adapter).resolve(), Path(a.out).resolve()
    t0 = time.time()

    cfg = json.load(open(adir / "adapter_config.json", encoding="utf-8"))
    assert cfg.get("peft_type") == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora")
    assert not cfg.get("modules_to_save") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern")
    assert cfg.get("bias", "none") == "none" and not cfg.get("fan_in_fan_out")
    scale = cfg["lora_alpha"] / cfg["r"]

    with safe_open(str(adir / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
        mods = sorted(k[len(PREFIX):k.index(".lora_A.")] for k in keys if ".lora_A." in k)
        mods_b = sorted(k[len(PREFIX):k.index(".lora_B.")] for k in keys if ".lora_B." in k)
        assert mods and mods == mods_b and len(keys) == 2 * len(mods), "unexpected adapter tensors"
        lora = {m: (f.get_tensor(f"{PREFIX}{m}.lora_A.weight").float(),
                    f.get_tensor(f"{PREFIX}{m}.lora_B.weight").float()) for m in mods}
    weight_map = json.load(open(base / "model.safetensors.index.json", encoding="utf-8"))["weight_map"]
    target = {f"{m}.weight": m for m in mods}
    missing = [t for t in target if t not in weight_map]
    assert not missing, f"LoRA targets not in the base checkpoint: {missing[:5]}"
    groups: dict[str, int] = {}
    for m in mods:
        groups[m.split(".")[0]] = groups.get(m.split(".")[0], 0) + 1
    print(f"adapter {adir.name}: r={cfg['r']} alpha={cfg['lora_alpha']} (scale {scale:g}), {len(mods)} modules {groups}",
          flush=True)

    need = sum(p.stat().st_size for p in base.iterdir() if p.is_file()) * 1.05
    out.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(out).free > need, "not enough disk for the merged checkpoint"
    merged, changed, delta_rel, shards_sha = 0, [], [], {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(base / shard), "pt") as f:
            meta = f.metadata()
        tensors = load_file(str(base / shard))
        n = 0
        for name in list(tensors):
            if name not in target:
                continue
            A, B = lora[target[name]]
            w = tensors[name]
            assert w.dtype == torch.bfloat16 and w.shape == (B.shape[0], A.shape[1]), name
            d = (B @ A) * scale
            new = (w.float() + d).to(torch.bfloat16)
            changed.append(float((new != w).float().mean()))
            delta_rel.append(float(d.norm() / w.float().norm()))
            tensors[name] = new
            n += 1
        save_file(tensors, str(out / shard), metadata=meta)
        del tensors
        shards_sha[shard] = sha256(out / shard)
        merged += n
        print(f"  {shard}: merged {n} tensors", flush=True)
    assert merged == len(mods), f"merged {merged}, expected {len(mods)}"
    assert a.allow_unchanged or min(changed) > 0, "a merged tensor did not change"

    copied = []
    for p in sorted(base.iterdir()):
        if p.is_file() and not WEIGHTS.search(p.name) and p.name != "merge_info.json":
            shutil.copy2(p, out / p.name)
            copied.append(p.name)
    shutil.copy2(base / "model.safetensors.index.json", out / "model.safetensors.index.json")
    info = {
        "what": a.what,
        "base": str(base.relative_to(ROOT)), "adapter": str(adir.relative_to(ROOT)), "torch": torch.__version__,
        "adapter_config": {k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules")},
        "adapter_sha256": sha256(adir / "adapter_model.safetensors"),
        "merged_modules": merged, "module_groups": groups,
        "changed_fraction_min_mean": [round(min(changed), 4), round(sum(changed) / len(changed), 4)],
        "delta_rel_norm_mean_max": [round(sum(delta_rel) / len(delta_rel), 6), round(max(delta_rel), 6)],
        "copied_from_base": copied, "shard_sha256": shards_sha,
        "gb": round(sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / 1e9, 2),
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(info, open(out / "merge_info.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: info[k] for k in ("merged_modules", "changed_fraction_min_mean", "delta_rel_norm_mean_max",
                                            "gb", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
