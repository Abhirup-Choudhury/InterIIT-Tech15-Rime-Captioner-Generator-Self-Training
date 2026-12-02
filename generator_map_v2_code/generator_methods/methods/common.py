"""Small shared helpers: logging, json / jsonl, configs, running a command into a log file."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


# ---- moving the project folder: paths stored in run files (evals.json, probes, arms, checkpoint meta, the reference
# pool) were written as absolute paths on the machine that made them. They are rewritten to this checkout on read.
_HERE_REPO = Path(__file__).resolve().parents[2]
OLD_ROOTS = [r for r in os.environ.get("BUILD_OLD_ROOTS", "").split(":") if r]


def relocate(obj):
    """Every string in obj that starts with an old project root -> the same path under this checkout (no-op when the
    project has not moved). BUILD_OLD_ROOTS (colon-separated) adds more old roots."""
    if isinstance(obj, dict):
        return {k: relocate(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [relocate(v) for v in obj]
    if isinstance(obj, str):
        here = str(_HERE_REPO)
        if obj.startswith("/") and "/generator_" in obj and not Path(obj).exists():   # another machine's absolute path:
            return here + obj[obj.index("/generator_"):]                               # re-root at its generator_* folder
        for r in OLD_ROOTS:
            r = r.rstrip("/")
            if r != here and (obj == r or obj.startswith(r + "/")):
                return here + obj[len(r):]
    return obj


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_json(p) -> dict:
    return relocate(json.loads(Path(p).read_text(encoding="utf-8")))


def save_json(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def jsonl(p) -> list[dict]:
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def write_jsonl(p, rows) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)


def h01(s: str) -> float:
    """A fixed pseudo-random number in [0, 1) for a string (deterministic subsets and orders)."""
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)


def sh(cmd: list, log_file: Path, cwd: Path, env: dict | None = None, echo_prefix: str = "    ") -> None:
    """Run cmd with its output appended to log_file; lines that start with '[' (our log lines) or carry an error are
    echoed. A non-zero exit stops the pipeline with the log's path."""
    cmd = [str(c) for c in cmd]
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    full_env = dict(os.environ, **(env or {}))
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  (cwd {cwd})  {' '.join(cmd)}"
                 + (f"   env {env}" if env else "") + "\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=str(cwd), env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1)
        try:
            for line in p.stdout:
                fh.write(line)
                fh.flush()
                if line.startswith("[") or "Traceback" in line or "Error" in line:
                    print(echo_prefix + line, end="", flush=True)
        except KeyboardInterrupt:
            p.terminate()
            raise
        rc = p.wait()
    if rc != 0:
        raise SystemExit(f"command failed (exit {rc}): {' '.join(cmd[:4])} ...; see {log_file}")
