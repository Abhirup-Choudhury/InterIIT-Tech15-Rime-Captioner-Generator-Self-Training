"""Checkpoints of a GRPO run: runs/<run>/ckpt/step_<N>/ = everything needed to continue after step N.

  lora.pt        trainable (LoRA) tensors by name        optimizer.pt   AdamW state
  state.json     step, total steps, seed, examiner totals, best eval, time trained so far
  adapter/       the same LoRA in PEFT format (for merging / inference outside this trainer)

All GPUs hold identical LoRA weights and optimizer state (checked every step), so rank 0 writes and every rank
reads. Sampling seeds and the data order are functions of (seed, step, rank): no RNG state has to be stored.
Writes are atomic: the directory is built under a temporary name and renamed.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch


def ckpt_root(run_dir) -> Path:
    return Path(run_dir) / "ckpt"


def list_steps(run_dir) -> list[int]:
    root = ckpt_root(run_dir)
    out = []
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and d.name.startswith("step_") and (d / "state.json").is_file():
                out.append(int(d.name.split("_")[1]))
    return sorted(out)


def latest(run_dir) -> Path | None:
    steps = list_steps(run_dir)
    return ckpt_root(run_dir) / f"step_{steps[-1]:06d}" if steps else None


def save(run_dir, step: int, model, named_params: list, optimizer, state: dict, keep_last: int = 3,
         keep_steps: tuple = ()) -> Path:
    root = ckpt_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step_{step:06d}"
    tmp = root / f".tmp_step_{step:06d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    torch.save({n: p.detach().cpu() for n, p in named_params}, tmp / "lora.pt")
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    model.save_pretrained(tmp / "adapter")
    json.dump(dict(state, step=step), open(tmp / "state.json", "w"), indent=1)
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    keep = set(list_steps(run_dir)[-keep_last:]) | set(keep_steps) | {step}
    for s in list_steps(run_dir):
        if s not in keep:
            shutil.rmtree(root / f"step_{s:06d}", ignore_errors=True)
    return final


def load(path, named_params: list, optimizer, device) -> dict:
    path = Path(path)
    saved = torch.load(path / "lora.pt", map_location="cpu")
    names = {n for n, _ in named_params}
    if names != set(saved):
        missing, extra = sorted(names - set(saved))[:3], sorted(set(saved) - names)[:3]
        raise RuntimeError(f"checkpoint {path} does not match the model's LoRA (missing {missing}, unexpected "
                           f"{extra}): were train.lora_r / lora_targets changed?")
    with torch.no_grad():
        for n, p in named_params:
            if saved[n].shape != p.shape:
                raise RuntimeError(f"checkpoint {path}: shape of {n} is {tuple(saved[n].shape)}, model has "
                                   f"{tuple(p.shape)}")
            p.copy_(saved[n].to(device=p.device, dtype=p.dtype))
    optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location=device))
    return json.load(open(path / "state.json"))


# keys that may differ between the run's saved config and the resume command (they do not change the model/optimizer
# shape or the meaning of the saved state)
RESUME_SAFE = ("log.", "ckpt.", "eval.every", "eval.at_start", "train.max_steps", "train.epochs", "train.lr",
               "train.grad_clip", "train.sync_check", "examiner.", "vllm.", "hw.cpu_affinity", "train.grad_ckpt",
               "train.head_ckpt", "train.head_chunk", "train.beta", "reward.", "rollout.max_new_tokens",
               "rollout.temperature", "rollout.top_p", "rollout.top_k", "train.skip_zero_spread")


def unsafe_changes(changes: dict) -> dict:
    return {k: v for k, v in changes.items() if not any(k.startswith(p) for p in RESUME_SAFE)}
