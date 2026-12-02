"""Config of the alternating loop: rime_grpo's config helpers (typed deep-merge, --set, diff) over loop/configs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rime_grpo"))
from rime_grpo.train.config import (ConfigError, _load_yaml, diff as _diff, flatten, load_file, merge, save,  # noqa: E402
                                    set_key)

CONFIGS = ROOT / "loop" / "configs"
DEFAULT = CONFIGS / "default.yaml"

# keys that may differ between a run's saved config and its resume command (they do not change the data order, the model
# shapes or the meaning of the saved optimizer state)
RESUME_SAFE = ("log.", "ckpt.", "eval.every", "eval.at_start", "run.max_steps", "run.max_hours", "run.stop_margin_min",
               "captioner.lr", "captioner.grad_clip", "captioner.min_lr_ratio", "captioner.sync_check",
               "captioner.max_kl", "captioner.max_truncated",
               "captioner.kl_", "captioner.adv_", "captioner.rollback_",
               "captioner.grad_ckpt", "captioner.head_chunk", "captioner.beta", "captioner.w_", "captioner.temperature",
               "captioner.top_", "captioner.max_new_tokens", "captioner.skip_zero_spread", "generator.lr_",
               "generator.beta", "generator.w_", "generator.compile", "generator.max_batch", 
               "generator.max_grad_norm", "converter.", "vllm.", "hw.cpu_affinity", "hw.cpu_workers_per_gpu")


def defaults() -> dict:
    return _load_yaml(DEFAULT)


def diff(cfg: dict, base: dict | None = None) -> dict:
    return _diff(cfg, base if base is not None else defaults())


def unsafe_changes(changes: dict) -> dict:
    return {k: v for k, v in changes.items() if not any(k.startswith(p) for p in RESUME_SAFE)}


def apply_sets(cfg: dict, overrides: list[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        set_key(cfg, k.strip(), v.strip())


def build(hw: str | None = None, config: str | None = None, overrides: list[str] | None = None,
          flags: dict | None = None) -> dict:
    cfg = defaults()
    if hw:
        p = CONFIGS / "hw" / f"{hw}.yaml"
        if not p.is_file():
            raise ConfigError(f"no hardware profile {p}; have: " + ", ".join(x.stem for x in p.parent.glob("*.yaml")))
        cfg = merge(cfg, _load_yaml(p))
    if config:
        cfg = merge(cfg, load_file(config))
    for k, v in (flags or {}).items():
        if v is not None:
            set_key(cfg, k, str(v))
    apply_sets(cfg, overrides or [])
    validate(cfg)
    return cfg


def load_resolved(path) -> dict:
    return merge(defaults(), _load_yaml(path))


def validate(cfg: dict) -> None:
    def need(cond, msg):
        if not cond:
            raise ConfigError(msg)
    c, g, r, h = cfg["captioner"], cfg["generator"], cfg["run"], cfg["hw"]
    n = len(h["gpus"])
    need(n >= 1, "hw.gpus is empty")
    need(not h["cpu_affinity"] or len(h["cpu_affinity"]) == n, "hw.cpu_affinity needs one entry per GPU (or none)")
    need(r["pattern"] and set(r["pattern"]) <= {"P1", "P2"}, "run.pattern must be a list of P1 / P2")
    need(r["max_steps"] > 0 or r["max_hours"] > 0, "set run.max_steps or run.max_hours")
    need(c["G"] >= 2 and g["G"] >= 2, "G must be at least 2 (a group of one has no advantage)")
    need(c["clips_per_step"] >= n and c["clips_per_step"] % n == 0,
         "captioner.clips_per_step must be a multiple of the number of GPUs")
    need(g["descriptions_per_step"] >= n and g["descriptions_per_step"] % n == 0,
         "generator.descriptions_per_step must be a multiple of the number of GPUs")
    need(g["precision"] in ("fp32", "tf32"), "generator.precision must be fp32 or tf32")
    need(r["pattern"].count("P1") and r["pattern"].count("P2"), "run.pattern needs both P1 and P2")
    need(r["pattern"] == ["P1", "P2"] or not cfg["data"]["swap_each_pass"],
         "block patterns need data.swap_each_pass: false (roles are fixed by the pattern, not by batch parity)")
    need(c["clips_per_step"] == g["descriptions_per_step"],
         "alternating batches need captioner.clips_per_step == generator.descriptions_per_step (one batch size)")
    need(c["lr_schedule"] in ("cosine", "constant"), "captioner.lr_schedule must be cosine or constant")
    need(c["sync_check_action"] in ("stop", "warn"), "captioner.sync_check_action must be stop or warn")
    need(c["grad_ckpt"] in ("all", "every_2", "none"), "captioner.grad_ckpt must be all, every_2 or none")
    need(cfg["eval"]["clips"] >= n, "eval.clips must be at least the number of GPUs")


__all__ = ["ConfigError", "apply_sets", "build", "defaults", "diff", "flatten", "load_resolved", "save",
           "unsafe_changes", "validate"]
