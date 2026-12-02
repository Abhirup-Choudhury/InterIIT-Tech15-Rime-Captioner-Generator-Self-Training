"""Checkpoints of the alternating loop (rime_grpo/train/ckpt.py, for two models).

runs/<run>/ckpt/step_<N>/ = everything needed to continue after step N:
  captioner_lora.pt   trainable captioner tensors by name      captioner_opt.pt   AdamW state
  captioner_safe.pt   the healthy captioner a rollback would restore
  captioner_adapter/  the same LoRA in PEFT format (on models/moss_r1_grpo200)
  generator_train.pt  trainable generator tensors by name      generator_opt.pt   AdamW state
  state.json          step, per-phase step counts, converter spend, time trained, best evals, reliability history

All GPUs hold identical weights and optimizer states (checked every step), so rank 0 writes and every rank reads.
Data order and sampling seeds are functions of (seed, step counts, rank): no RNG state has to be stored.
Writes are atomic (temporary directory, then rename). A merged, directly loadable generator (infer.py --ckpt) and the
captioner adapter are exported under runs/<run>/best/ when a held-out score improves, and under final/ at the end.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from config import ROOT  # noqa: F401  (puts rime_grpo on sys.path)
from rime_grpo.train.ckpt import ckpt_root, latest, list_steps

MIN_FREE_GB = 8.0


def free_gb(path) -> float:
    return shutil.disk_usage(path).free / 1e9


def _gen_named(gen) -> list:
    return [(n, p) for n, p in gen.model.named_parameters() if p.requires_grad]


def save(run_dir, step: int, model, cap_named: list, cap_opt, gen, state: dict, keep_last: int = 2,
         cap_safe: dict | None = None) -> Path:
    root = ckpt_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    if free_gb(root) < MIN_FREE_GB:
        raise OSError(f"only {free_gb(root):.1f} GB free under {root}: a checkpoint needs about 2.5 GB")
    final, tmp = root / f"step_{step:06d}", root / f".tmp_step_{step:06d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    torch.save({n: p.detach().cpu() for n, p in cap_named}, tmp / "captioner_lora.pt")
    torch.save(cap_opt.state_dict(), tmp / "captioner_opt.pt")
    if cap_safe is not None:
        torch.save(cap_safe, tmp / "captioner_safe.pt")        # what a rollback after a resume would restore
    model.save_pretrained(tmp / "captioner_adapter")
    torch.save({n: p.detach().cpu() for n, p in _gen_named(gen)}, tmp / "generator_train.pt")
    torch.save(gen.opt.state_dict(), tmp / "generator_opt.pt")
    json.dump(dict(state, step=step), open(tmp / "state.json", "w"), indent=1)
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    keep = set(list_steps(run_dir)[-keep_last:]) | {step}
    for s in list_steps(run_dir):
        if s not in keep:
            shutil.rmtree(root / f"step_{s:06d}", ignore_errors=True)
    return final


def _restore(named: list, saved: dict, what: str, path: Path) -> None:
    names = {n for n, _ in named}
    if names != set(saved):
        missing, extra = sorted(names - set(saved))[:3], sorted(set(saved) - names)[:3]
        raise RuntimeError(f"{path}: {what} tensors do not match the model (missing {missing}, unexpected {extra})")
    with torch.no_grad():
        for n, p in named:
            if saved[n].shape != p.shape:
                raise RuntimeError(f"{path}: shape of {n} is {tuple(saved[n].shape)}, model has {tuple(p.shape)}")
            p.copy_(saved[n].to(device=p.device, dtype=p.dtype))


def load(path, cap_named: list, cap_opt, gen, device) -> dict:
    path = Path(path)
    _restore(cap_named, torch.load(path / "captioner_lora.pt", map_location="cpu"), "captioner", path)
    cap_opt.load_state_dict(torch.load(path / "captioner_opt.pt", map_location=device))
    _restore(_gen_named(gen), torch.load(path / "generator_train.pt", map_location="cpu"), "generator", path)
    gen.opt.load_state_dict(torch.load(path / "generator_opt.pt", map_location=device))
    return json.load(open(path / "state.json"))


__all__ = ["latest", "list_steps", "load", "save", "free_gb", "MIN_FREE_GB"]
