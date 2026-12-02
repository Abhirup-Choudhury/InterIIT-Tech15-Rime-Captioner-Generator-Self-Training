"""Config loading for the GRPO trainer: defaults + hardware profile + experiment file + `key=value` overrides.

configs/train/default.yaml holds every key and is the schema: unknown keys are rejected, values keep the type of
their default (so `--set train.lr=2e-5` is a float and `--set rollout.G=4` an int).
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "train" / "default.yaml"
HW_DIR = ROOT / "configs" / "hw"


class ConfigError(ValueError):
    pass


def _load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def defaults() -> dict:
    return _load_yaml(DEFAULT)


def _coerce(value, like, key: str):
    """Give `value` the type of the default `like` (YAML reads 2e-5 as a string, 1 as an int where a float is meant)."""
    if like is None or value is None:
        return value
    if isinstance(like, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise ConfigError(f"{key}: expected true/false, got {value!r}")
    if isinstance(like, int):
        try:
            f = float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{key}: expected an integer, got {value!r}") from None
        if f != int(f):
            raise ConfigError(f"{key}: expected an integer, got {value!r}")
        return int(f)
    if isinstance(like, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{key}: expected a number, got {value!r}") from None
    if isinstance(like, str):
        return str(value)
    if isinstance(like, list):
        if not isinstance(value, list):
            raise ConfigError(f"{key}: expected a list, got {value!r}")
        return value
    return value


def merge(base: dict, over: dict, path: str = "") -> dict:
    """Deep-merge `over` into a copy of `base`; every key of `over` must exist in `base`."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        key = f"{path}{k}"
        if k not in base:
            raise ConfigError(f"unknown config key: {key} (see configs/train/default.yaml)")
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ConfigError(f"{key}: expected a section, got {v!r}")
            out[k] = merge(base[k], v, key + ".")
        else:
            out[k] = _coerce(v, base[k], key)
    return out


def set_key(cfg: dict, dotted: str, raw: str) -> None:
    """Apply one `a.b.c=value` override in place."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            raise ConfigError(f"unknown config key: {dotted} (see configs/train/default.yaml)")
        node = node[k]
    if keys[-1] not in node or isinstance(node[keys[-1]], dict):
        raise ConfigError(f"unknown config key: {dotted} (see configs/train/default.yaml)")
    node[keys[-1]] = _coerce(yaml.safe_load(raw), node[keys[-1]], dotted)


def load_file(path) -> dict:
    """An experiment file: only the keys it changes; `base: other.yaml` (relative to it) is applied first."""
    path = Path(path)
    d = _load_yaml(path)
    base = d.pop("base", None)
    if base and Path(base).name != DEFAULT.name:
        return _merge_loose(load_file(path.parent / base), d)
    return d


def _merge_loose(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge_loose(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build(hw: str | None = None, config: str | None = None, overrides: list[str] | None = None,
          flags: dict | None = None) -> dict:
    """defaults <- hardware profile <- experiment file <- launcher flags (dotted keys) <- --set overrides."""
    cfg = defaults()
    if hw:
        p = HW_DIR / f"{hw}.yaml"
        if not p.is_file():
            raise ConfigError(f"no hardware profile {p.relative_to(ROOT)}; have: "
                              + ", ".join(sorted(x.stem for x in HW_DIR.glob("*.yaml"))))
        cfg = merge(cfg, _load_yaml(p))
    if config:
        cfg = merge(cfg, load_file(config))
    for k, v in (flags or {}).items():
        if v is not None:
            set_key(cfg, k, str(v))
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        set_key(cfg, k.strip(), v.strip())
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    def need(cond, msg):
        if not cond:
            raise ConfigError(msg)
    r, t, w, e = cfg["rollout"], cfg["train"], cfg["reward"], cfg["examiner"]
    need(cfg["data"]["sample"] in ("10k", "20k"), "data.sample must be 10k or 20k")
    need(cfg["data"]["limit"] >= 0, "data.limit must be >= 0")
    need(r["G"] >= 2, "rollout.G must be at least 2 (a group of one has no advantage)")
    need(0 < r["temperature"], "rollout.temperature must be > 0")
    need(0 < r["top_p"] <= 1, "rollout.top_p must be in (0, 1]")
    n_gpu = len(cfg["hw"]["gpus"])
    need(n_gpu >= 1, "hw.gpus is empty")
    need(t["clips_per_step"] >= n_gpu and t["clips_per_step"] % n_gpu == 0,
         f"train.clips_per_step ({t['clips_per_step']}) must be a multiple of the number of GPUs ({n_gpu})")
    need(t["lr"] > 0, "train.lr must be > 0")
    need(t["lr_schedule"] in ("cosine", "constant"), "train.lr_schedule must be cosine or constant")
    need(0 <= t["warmup_ratio"] < 1, "train.warmup_ratio must be in [0, 1)")
    need(t["beta"] >= 0, "train.beta must be >= 0")
    need(t["grad_ckpt"] in ("all", "every_2", "none"), "train.grad_ckpt must be all, every_2 or none")
    need(t["lora_targets"] in ("llm", "llm+audio"), "train.lora_targets must be llm or llm+audio")
    need(t["sync_check_action"] in ("stop", "warn"), "train.sync_check_action must be stop or warn")
    need(w["tau2"] > w["tau1"] > 0, "reward.tau2 must be greater than reward.tau1")
    need(e["backend"] in ("api", "local"), "examiner.backend must be api or local")
    need(e["api"]["concurrency"] >= e["api"]["min_concurrency"] >= 1, "examiner.api concurrency limits are inconsistent")
    aff = cfg["hw"]["cpu_affinity"]
    need(not aff or len(aff) == n_gpu, "hw.cpu_affinity needs one entry per GPU (or none)")


def flatten(cfg: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def diff(cfg: dict, base: dict | None = None) -> dict:
    """{dotted key: (default, value)} for every value that differs from `base` (the defaults)."""
    a, b = flatten(base if base is not None else defaults()), flatten(cfg)
    return {k: (a.get(k), v) for k, v in b.items() if a.get(k) != v}


def save(cfg: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def load_resolved(path) -> dict:
    return merge(defaults(), _load_yaml(path))
