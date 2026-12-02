"""Run generator_eval on one model's generated audio (in its own process, so a crash or the 18 GB judge model never leaks)."""
import json
import os
import subprocess
import sys
from pathlib import Path

from .paths import DATA, EVAL_DIR, LOCK, MAIN_PYTHON, ROOT

DB = DATA / "raw" / "training-ground-truth" / "training_dataset.sqlite"
PARQUET_ROOT = DATA / "parquet_root"


def _cuda_libs() -> str:
    """onnxruntime-gpu (IndicConformer) needs the cuDNN library that pip put under site-packages/nvidia/*/lib; without this
    on LD_LIBRARY_PATH it silently falls back to the CPU (several times slower)."""
    base = MAIN_PYTHON.parent.parent / "lib" / "python3.12" / "site-packages" / "nvidia"
    return str(base / "cudnn" / "lib") if (base / "cudnn" / "lib").is_dir() else ""     # only cuDNN: exposing all of them breaks torch's JIT (NVRTC)


NOISE = ("onnxruntime", "[m", "FRAME_DURATION_MS", "TryGetProviderInfo_CUDA", "UserWarning", "warnings.warn", "FutureWarning")


def eval_env() -> dict:
    env = dict(os.environ)
    libs = _cuda_libs()
    if libs:
        env["LD_LIBRARY_PATH"] = libs + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env.update(GENEVAL_DB=str(DB), GENEVAL_DATASET_DIR=str(PARQUET_ROOT), GENEVAL_LLM_BACKEND="local",
               HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    return env


def ckpt_hash(model: str) -> str:
    """Checkpoint identity for the run manifest: the tree hash from models.lock.json."""
    if model.endswith(("-ft", "-voices")):                 # fine-tuned models: hashes written by their merge step (FT_MODEL_DIR)
        h = Path(os.environ.get("FT_MODEL_DIR") or ROOT.parent / "generator_fine_tune" / "checkpoints" / "full" / "merged") / "hashes.json"
        return f"{model}:{json.loads(h.read_text())['tree_sha256']}" if h.exists() else f"{model}: no hashes.json"
    if not LOCK.exists():
        return "unknown (no models.lock.json)"
    lock = json.loads(LOCK.read_text(encoding="utf-8"))["models"]
    names = [model]
    parts = [f"{n}:{lock[n]['commit'][:12]}:{lock[n]['tree_sha256']}" for n in names if n in lock]
    return "+".join(parts) or f"{model}: not in the lock file"


def _run(cmd: list[str], log_path: Path, label: str) -> int:
    """Run a command, stream its output to the console and a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=EVAL_DIR, env=eval_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in p.stdout:
                fh.write(line)                                           # the log file keeps everything
                if line.strip() and not any(n in line for n in NOISE):    # the console skips known library noise
                    sys.stdout.write(f"    [{label}] {line}")
        except KeyboardInterrupt:
            p.terminate()
            raise
    return p.wait()


def ensure_reference(ref_items_file: Path, n: int, log_path: Path) -> bool:
    """The frozen naturalness reference (real clips) for both languages; built once, then reused by every model and every round."""
    ok = True
    for lang in ("hindi", "tamil"):
        if (EVAL_DIR / "cache" / f"reference_{lang}.npz").exists():
            print(f"    naturalness reference for {lang}: already built")
            continue
        print(f"    building the naturalness reference for {lang} ({n} real clips) ...")
        ids = [l.strip() for l in ref_items_file.read_text().splitlines() if l.strip().startswith(lang[:2])]     # hi_... / ta_...
        inc = log_path.parent / f"reference_include_{lang}.txt"
        inc.parent.mkdir(parents=True, exist_ok=True)
        inc.write_text("".join(i + "\n" for i in ids), encoding="utf-8")
        rc = _run([str(MAIN_PYTHON), "cli.py", "reference", "--language", lang, "--n", str(n), "--include", str(inc)],
                  log_path, f"reference-{lang}")
        ok &= rc == 0
    return ok


def run_eval(model: str, run_dir: Path, items_file: Path, k: int, profile: str, log_path: Path) -> int:
    mode = "eval" if k >= 2 else "train"                  # the evaluator wants K >= 2 in eval mode (diversity) and K = 1 in train mode
    cmd = [str(MAIN_PYTHON), "cli.py", "run", "--run-dir", str(run_dir), "--mode", mode, "--profile", profile,
           "--items", str(items_file), "--ckpt-hash", ckpt_hash(model)]
    return _run(cmd, log_path, f"eval {model}")
