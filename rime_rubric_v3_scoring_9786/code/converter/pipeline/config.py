"""Run configuration: config.toml defaults overridden by CLI flags. Frozen, so a worker cannot mutate shared state.
Relative paths in config.toml are resolved against benchmarking_converter/; paths given on the command line are
resolved against the current directory (convert.py makes them absolute)."""
from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, fields

try:
    import tomllib
except ImportError:                                  # Python < 3.11
    import tomli as tomllib                          # type: ignore[no-redef]

from . import HERE

DEFAULT_CONFIG = os.path.join(HERE, "config.toml")

# config.toml [section] key -> Config field
TOML_KEYS = {
    ("paths", "out_dir"): "out_dir", ("paths", "logs_dir"): "logs_dir", ("paths", "prompt"): "prompt",
    ("input", "max_words"): "max_words", ("input", "desc_field"): "desc_field",
    ("model", "model"): "model", ("model", "max_tokens"): "max_tokens", ("model", "temperature"): "temperature",
    ("model", "seed"): "seed", ("model", "cache_control"): "cache_control",
    ("model", "reasoning_enabled"): "reasoning_enabled",
    ("model", "provider_only"): "provider_only", ("model", "provider_ignore"): "provider_ignore",
    ("model", "allow_fallbacks"): "allow_fallbacks", ("model", "keep_raw"): "keep_raw",
    ("limits", "workers"): "workers", ("limits", "max_calls"): "max_calls", ("limits", "ramp_start"): "ramp_start",
    ("limits", "ramp_step"): "ramp_step", ("limits", "ramp_every"): "ramp_every", ("limits", "hold_s"): "hold_s",
    ("timeouts", "call_s"): "call_timeout_s", ("timeouts", "clip_s"): "clip_timeout_s",
    ("retry", "max_attempts"): "max_attempts", ("retry", "empty_reply_wait_s"): "empty_reply_wait_s",
    ("breaker", "window"): "breaker_window", ("breaker", "skip_n"): "breaker_skip_n",
    ("breaker", "retry_n"): "breaker_retry_n",
    ("progress", "line_s"): "progress_line_s", ("progress", "summary_s"): "summary_s",
    ("progress", "key_check_every"): "key_check_every",
}
CONFIG_PATH_FIELDS = ("out_dir", "logs_dir")


@dataclass(frozen=True)
class Config:
    # inputs / outputs
    input: str | None = None                 # the captioner's prediction file (JSONL / JSON list / CSV)
    captioner: str | None = None             # keep only the lines whose "model" is this (a file with several captioners)
    out_dir: str = "out"                     # default home of <name>.sqlite and <name>.claims.jsonl
    db: str | None = None                    # state DB; default <out_dir>/<input name>.sqlite
    export: str | None = None                # claims JSONL written after every run; default <db name>.claims.jsonl
    logs_dir: str = "logs"
    prompt: str = "v7"                       # converter/prompts/<prompt>
    # input handling
    max_words: int = 300                     # PS rule: only the first 300 words of a description count (0 = no cut)
    desc_field: str | None = None            # field holding the description; default: the first of DESC_KEYS present
    # request: identical to updated_dataset/config.toml [model] (checked against converter.FROZEN at start)
    model: str = "deepseek/deepseek-v4-flash-0731"
    max_tokens: int = 8192
    temperature: float = 0.0
    seed: int = -1                           # -1 = not sent (baidu/fp8 does not support it)
    reasoning_enabled: bool = False
    cache_control: bool = False
    provider_only: tuple[str, ...] = ("baidu/fp8",)
    provider_ignore: tuple[str, ...] = ()
    allow_fallbacks: bool = False
    keep_raw: bool = True
    # concurrency
    workers: int = 12
    max_calls: int = 32
    ramp_start: int = 8
    ramp_step: int = 4
    ramp_every: int = 50
    hold_s: float = 60.0
    # timeouts
    call_timeout_s: float = 180.0
    clip_timeout_s: float = 900.0
    # retries / breaker
    max_attempts: int = 4
    empty_reply_wait_s: float = 20.0
    breaker_window: int = 20
    breaker_skip_n: int = 10
    breaker_retry_n: int = 15
    # progress
    progress_line_s: float = 30.0
    summary_s: float = 600.0
    key_check_every: int = 1000
    # per-run options (CLI only)
    limit: int | None = None
    clips: tuple[str, ...] | None = None
    retry_failed: bool = False
    redo_stale: bool = False
    redo_changed: bool = False
    redo: tuple[str, ...] = ()
    dry_run: bool = False
    export_jsonl: str | None = None
    export_dir: str | None = None
    repostprocess: bool = False
    status: bool = False
    report: bool = False
    verbose: bool = False
    ignore_balance: bool = False
    max_cost_usd: float | None = None
    api_key: str | None = None
    unfrozen: bool = False                   # allow a converter setting that differs from converter.FROZEN


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(HERE, p))


def _name(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".claims.jsonl", ".sqlite", ".jsonl", ".json", ".csv"):
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return os.path.splitext(base)[0]


def load_config(path: str | None = None, overrides: dict | None = None) -> Config:
    """config.toml (benchmarking_converter/config.toml by default) + overrides (CLI values; None = not given).
    Derives the DB and export paths from the input file name when they are not given."""
    values: dict = {}
    p = path or DEFAULT_CONFIG
    if os.path.isfile(p):
        with open(p, "rb") as fh:
            data = tomllib.load(fh)
        for (sec, key), name in TOML_KEYS.items():
            if key in data.get(sec, {}):
                v = data[sec][key]
                values[name] = tuple(v) if isinstance(v, list) else v
        for k in CONFIG_PATH_FIELDS:
            if k in values:
                values[k] = _abs(values[k])
    elif path:
        raise FileNotFoundError(f"config file not found: {path}")
    if values.get("desc_field") == "":
        values["desc_field"] = None
    for k, v in (overrides or {}).items():
        if v is not None:
            values[k] = v
    names = {f.name for f in fields(Config)}
    bad = sorted(set(values) - names)
    if bad:
        raise KeyError(f"unknown config keys: {bad}")
    for k in CONFIG_PATH_FIELDS:
        values[k] = values[k] if k in values and os.path.isabs(values[k]) else _abs(values.get(k, getattr(Config, k)))
    if not values.get("db") and values.get("input"):
        name = _name(values["input"])
        if values.get("captioner"):
            name += "." + re.sub(r"[^\w.-]+", "_", values["captioner"])
        values["db"] = os.path.join(values["out_dir"], name + ".sqlite")
    if not values.get("export") and values.get("db"):
        values["export"] = os.path.join(os.path.dirname(values["db"]), _name(values["db"]) + ".claims.jsonl")
    return Config(**values)


def public_dict(cfg: Config) -> dict:
    """The config as logged (no key)."""
    d = dataclasses.asdict(cfg)
    d.pop("api_key", None)
    return d
