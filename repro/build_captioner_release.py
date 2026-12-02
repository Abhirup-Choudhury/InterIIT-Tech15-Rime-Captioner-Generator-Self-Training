#!/usr/bin/env python3
"""Build the two released captioners as MERGED HF folders, with SHA256SUMS and MODEL_CARD.json each.

  c1  release/captioner_c1_sft_grpo   = MOSS-Audio-8B-Instruct + round-1 SFT LoRA (merged = rime_grpo/models/moss_round1)
                                        + run6k GRPO adapter_step200 (merged = models/moss_r1_grpo200)
  c2  release/captioner_c2_combined   = c1 + the combined-loop captioner LoRA (loop/runs/alt6k_v2/best/captioner_lora,
                                        loop step 40, the best saved combined-loop captioner), merged

Merge rule (same as rime_grpo/scripts/merge_round1.py and loop/merge_step200.py): W <- bf16(f32(W) + alpha/r * B @ A).

    rime_grpo/.venv/bin/python repro/build_captioner_release.py [--out release] [--copy]

c1 is taken from models/moss_r1_grpo200 when its shards match the sha256 recorded in its merge_info.json (hard links
unless --copy; rebuilt with loop/merge_step200.py otherwise). c2 is merged with loop/merge_step200.py.
Both get SHA256SUMS (every file) and MODEL_CARD.json (lineage). Existing complete folders are only re-verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

C1_SRC = REPO / "models" / "moss_r1_grpo200"
ROUND1 = REPO / "rime_grpo" / "models" / "moss_round1"
GRPO200 = REPO / "models" / "grpo_run6k_step200"
C2_ADAPTER = REPO / "loop" / "runs" / "alt6k_v2" / "best" / "captioner_lora"


def sha256_if(p: Path):
    """sha256 of an adapter when it is on this machine (a fresh rebuild keeps its adapters elsewhere)."""
    return sha256(p) if p.is_file() else None


def sha256(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_sums(d: Path) -> dict:
    sums = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.name not in ("SHA256SUMS",):
            sums[p.name] = sha256(p)
    (d / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()), encoding="utf-8")
    return sums


def verify_sums(d: Path) -> bool:
    f = d / "SHA256SUMS"
    if not f.is_file():
        return False
    for line in f.read_text(encoding="utf-8").splitlines():
        h, n = line.split("  ", 1)
        if not (d / n).is_file() or sha256(d / n) != h:
            print(f"  MISMATCH {d.name}/{n}", flush=True)
            return False
    return True


def shards_match_merge_info(d: Path) -> bool:
    mi = json.load(open(d / "merge_info.json", encoding="utf-8"))
    for shard, h in mi["shard_sha256"].items():
        if sha256(d / shard) != h:
            print(f"  {d.name}/{shard}: sha256 differs from merge_info.json", flush=True)
            return False
    return True


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        q = dst / p.name
        if q.exists():
            q.unlink()
        if copy:
            shutil.copy2(p, q)
        else:
            os.link(p, q)


def card(name: str, lineage: list[dict], extra: dict) -> dict:
    return {"name": name, "team": "9786", "kind": "captioner (audio -> English description)",
            "format": "merged Hugging Face folder (bf16 safetensors); load with vLLM or transformers, "
                      "trust_remote_code=True; no adapter",
            "architecture": "MOSS-Audio-8B-Instruct (Whisper-style audio encoder + DeepStack + audio_adapter + Qwen3-8B)",
            "lineage": lineage, **extra, "built": time.strftime("%Y-%m-%d %H:%M:%S")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "release"))
    ap.add_argument("--copy", action="store_true", help="copy c1's files instead of hard-linking them")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    base_lineage = [
        {"stage": "base", "model": "OpenMOSS-Team/MOSS-Audio-8B-Instruct",
         "revision": "d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d"},
        {"stage": "round 1, stage 1 (independent training): SFT", "what": "round-1 LoRA r32/alpha64 (notebook "
         "captioner_sft_round1.ipynb, 1 epoch, 2,908 steps, val 0.12771), merged -> moss_round1",
         "adapter_sha256": sha256_if(REPO / "models" / "round1_lora" / "adapter_model.safetensors")},
        {"stage": "round 1, stage 1 (independent training): GRPO", "what": "rime_grpo run6k (375 steps on 6,000 clips of sample_10k; "
         "QA examiner reward ESR + ECTR + length), adapter_step200 (best held-out reward), merged",
         "adapter_sha256": sha256_if(GRPO200 / "adapter_model.safetensors")},
    ]

    # ---- c1
    c1 = out / "captioner_c1_sft_grpo"
    print(f"c1 -> {c1}", flush=True)
    if not verify_sums(c1):
        if not shards_match_merge_info(C1_SRC):
            print("models/moss_r1_grpo200 does not match its merge_info.json: rebuilding it", flush=True)
            subprocess.run([PY, str(REPO / "loop" / "merge_step200.py"), "--base", str(ROUND1),
                            "--adapter", str(GRPO200), "--out", str(c1)], check=True)
        else:
            link_or_copy(C1_SRC, c1, a.copy)
        json.dump(card("captioner_c1_sft_grpo", base_lineage,
                       {"trained_on": "SFT: notebook-07 synthetic train_tx set; GRPO: rime_grpo/sample_10k.txt "
                                      "(first 6,000 of the seeded pool)",
                        "merge_info": "merge_info.json (adapter + shard sha256 of the last merge)"}),
                  open(c1 / "MODEL_CARD.json", "w", encoding="utf-8"), indent=1)
        write_sums(c1)
        assert verify_sums(c1)
    print("c1 OK", flush=True)

    # ---- c2
    c2 = out / "captioner_c2_combined"
    print(f"c2 -> {c2}", flush=True)
    if not verify_sums(c2):
        mi = c2 / "merge_info.json"
        ok = mi.is_file() and json.load(open(mi))["adapter_sha256"] == sha256(C2_ADAPTER / "adapter_model.safetensors") \
            and shards_match_merge_info(c2)
        if not ok:
            subprocess.run([PY, str(REPO / "loop" / "merge_step200.py"), "--base", str(c1),
                            "--adapter", str(C2_ADAPTER), "--out", str(c2),
                            "--what", "captioner c2 = c1 + combined-loop captioner LoRA "
                                      "(loop/runs/alt6k_v2/best/captioner_lora, step 40), merged"], check=True)
        info = json.load(open(C2_ADAPTER.parent / "captioner_info.json", encoding="utf-8"))
        lineage = base_lineage + [{
            "stage": "round 1, stage 2 (combined RL: captioner <-> generator loop, loop/; each reward includes the other model's evaluation)",
            "run": "loop/runs/alt6k_v2 (config loop/configs/run6k_1pass_safe.yaml)",
            "step": info["step"], "step_AB": info["step_AB"],
            "what": "LoRA r32/alpha64 trained by GRPO with reward 0.6 claim + 0.4 audio round-trip + 0.2 length; "
                    "best held-out checkpoint of the run (the run stopped at half-step 41 on the drift guard)",
            "selected_by": f"loop held-out rubric score (64 clips loop/data/test64.txt, converter qwen3.7-flash v7s): "
                           f"{info['score']} /10, {info['change_from_start']['delta']:+.3f} "
                           f"[{info['change_from_start']['lo']:+.3f}, {info['change_from_start']['hi']:+.3f}] vs step 0",
            "adapter_sha256": sha256(C2_ADAPTER / "adapter_model.safetensors")}]
        json.dump(card("captioner_c2_combined", lineage,
                       {"trained_on": "loop/data/train.txt (from rime_grpo/sample_10k.txt), alternate 32-clip batches",
                        "merge_info": "merge_info.json"}),
                  open(c2 / "MODEL_CARD.json", "w", encoding="utf-8"), indent=1)
        write_sums(c2)
        assert verify_sums(c2)
    print("c2 OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
