"""The results store of one run (SPEC 12.1): <RUN_DIR>/<run_id>/results/ with manifest.json, Parquet tables
(inputs, checks, samples, items), measurements.jsonl, features.npz and llm_raw.jsonl. It is the record of the run;
scores and reports are computed from it alone."""
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from core import settings
from metrics.diversity import METHODS
from metrics.tags import FAMILIES

LIBRARIES = ("numpy", "scipy", "torch", "transformers", "speechbrain", "onnxruntime", "onnx", "jiwer", "pyarrow",
             "praat-parselmouth", "soundfile", "scikit-learn", "pydantic", "openai")
_STR, _INT, _F, _B = pa.string(), pa.int32(), pa.float64(), pa.bool_()
_DIVERSITY = pa.struct([("pass_rule", _STR), ("k", _INT), ("n_pass", _INT)] +
                       [f for m in METHODS for f in ((f"count_{m}", _INT), (f"points_{m}", _F),
                                                     (f"points_{m}_minus1", _F))])
SCHEMAS = {
    "inputs": pa.schema([("clip_id", _STR), ("k", _INT), ("path", _STR), ("wav_sha256", _STR), ("native_sr", _INT),
                         ("duration_s", _F), ("rejected", _STR), ("warning", _STR)]),
    "checks": pa.schema([("clip_id", _STR), ("k", _INT), ("check_id", _STR), ("atomic_id", _STR),
                         ("item_type", _STR), ("route", _STR), ("met", _B), ("target", _STR), ("measured", _STR),
                         ("tracker", _STR), ("note", _STR), ("cached", _B)]),
    "samples": pa.schema([("clip_id", _STR), ("k", _INT), ("rejected", _STR), ("transcript", _STR),
                          ("reference_norm", _STR), ("transcript_norm", _STR), ("cer", _F), ("broken", _B),
                          ("judged", _B), ("share_pess", _F), ("share_opt", _F), ("share_pess_nofixed", _F),
                          ("share_opt_nofixed", _F), ("share_est", _F),
                          ("passes", pa.struct([(r, _B) for r in settings.DIVERSITY_PASS_RULES]))]),
    "items": pa.schema([("clip_id", _STR), ("source", _STR), ("language", _STR), ("text", _STR),
                        ("description", _STR), ("claims_status", _STR), ("n_samples", _INT),
                        ("tags", pa.struct([(f, _STR) for f in FAMILIES])), ("cer_mean", _F),
                        ("diversity", pa.struct([(r, _DIVERSITY) for r in settings.DIVERSITY_PASS_RULES]))]),
}


def write_table(results_dir: Path, name: str, rows: list[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMAS[name]), results_dir / f"{name}.parquet")


def read_table(results_dir: Path, name: str) -> list[dict]:
    return pq.read_table(results_dir / f"{name}.parquet").to_pylist()


def write_features(results_dir: Path, rows: list[dict]) -> None:
    """features.npz: per scored sample its key, DSP-30, mHuBERT (fp16) and ECAPA embedding."""
    arr = lambda key, dtype: np.array([r[key] for r in rows], dtype=dtype).reshape(len(rows), -1) if rows \
        else np.zeros((0, 0), dtype)
    np.savez(results_dir / "features.npz",
             clip_id=np.array([r["clip_id"] for r in rows], dtype=str), k=np.array([r["k"] for r in rows], dtype=int),
             wav_sha256=np.array([r["wav_sha256"] for r in rows], dtype=str),
             dsp=arr("dsp", np.float32), mhubert=arr("mhubert", np.float16), ecapa=arr("ecapa", np.float32))


def read_features(results_dir: Path) -> dict[tuple[str, int], dict]:
    z = np.load(results_dir / "features.npz")
    return {(str(c), int(k)): {"dsp": d, "mhubert": m, "ecapa": e}
            for c, k, d, m, e in zip(z["clip_id"], z["k"], z["dsp"], z["mhubert"], z["ecapa"])}


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=settings.ROOT, capture_output=True, text=True, timeout=20,
                              check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _version(lib: str) -> str | None:
    try:
        return importlib.metadata.version(lib)
    except importlib.metadata.PackageNotFoundError:
        return None


def settings_snapshot() -> dict:
    """Every UPPERCASE constant of settings.py, JSON-ready (paths and tuples as strings and lists)."""
    raw = {k: v for k, v in vars(settings).items() if k.isupper()}
    return json.loads(json.dumps(_keys_to_str(raw), default=str, sort_keys=True))


def _keys_to_str(x):
    if isinstance(x, dict):
        return {str(k): _keys_to_str(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_keys_to_str(v) for v in x]
    return x


def write_manifest(results_dir: Path, run_info: dict) -> dict:
    """manifest.json: what produced this run (code, models, settings, environment) plus run_info."""
    dirty = _git("status", "--porcelain", "--", ".", "../dune/proxy")
    manifest = {
        **run_info,
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": None if dirty is None else bool(dirty),
        "pins": {str(p.relative_to(settings.ROOT.parent)): v for p, v in settings.PINS.items()},
        "python": platform.python_version(), "platform": platform.platform(),
        "libraries": {lib: _version(lib) for lib in LIBRARIES},
        "settings": settings_snapshot(),
    }
    (results_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False))
    return manifest


def read_manifest(results_dir: Path) -> dict:
    return json.loads((results_dir / "manifest.json").read_text())
