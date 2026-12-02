"""The generator system's back end, shared by generator_claims and generator_raft_dsp (main venv):

  claims_json -> the atomics the renderer acts on (number-grounding applied and counted)
  render_dir  every <clip>/<k>.wav of a sample folder through generator_dsp's renderer (dsp.render.job: measure, fix
              only the failing claims, keep an edit only if more DSP claims are met), in CPU processes, resumable,
              one log line per sample in <dst>/render_log.jsonl
  evaluate_dir  generator_eval `run --mode eval` on a folder, in the benchmark's own eval environment (local judge,
              the given profile), so the numbers are comparable item by item with the benchmark's runs
Variants (which renderer groups run): all = the seven groups; safe = onset, loudness, room, noise, channel (the groups
whose naturalness proxy stayed at 0.49-0.50 in Stage A)."""
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import paths
from .common import log
from .schema import dsp_ids, flatten, grounded

ALL = ["timeline", "pitch", "onset", "loudness", "room", "noise", "channel"]
VARIANTS = {"all": ALL, "safe": ["onset", "loudness", "room", "noise", "channel"]}


def caps(name: str = "default") -> dict:
    """The renderer's edit limits, from generator_dsp's Stage A config (the ones Stage A was scored with)."""
    return json.loads((paths.DSP / "configs" / "stage_a.json").read_text())["caps"][name]


def atomics_for_render(claims_json: dict, description: str, ground: bool = True) -> tuple[list[dict], int]:
    """(atomics, removed by the number-grounding rule). Non-DSP atomics are kept too: the renderer only acts on DSP
    groups, and the keep-or-revert rule counts DSP claims only."""
    at = flatten(claims_json)
    if not ground:
        return at, 0
    D = dsp_ids()
    dsp = [a for a in at if a["atomic_id"] in D]
    kept, removed = grounded(dsp, description)
    return [a for a in at if a["atomic_id"] not in D] + kept, len(removed)


def render_dir(src: Path, dst: Path, jobs_in: list[tuple[str, int]], atomics: dict, texts: dict, groups: list[str],
               cap: dict, workers: int, label: str) -> dict:
    """Render src/<clip>/<k>.wav -> dst/<clip>/<k>.wav for the (clip, k) pairs given. A missing source sample is
    counted (not rendered). Already rendered files are kept."""
    from core import data
    from dsp.render import job
    jobs, missing = [], 0
    for cid, k in jobs_in:
        s, d = src / cid / f"{k}.wav", dst / cid / f"{k}.wav"
        if d.exists():
            continue
        if not s.exists():
            missing += 1
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        seed = int(hashlib.sha256(f"{cid}|{k}".encode()).hexdigest()[:8], 16)
        jobs.append((str(s), str(d), atomics[cid], data.reference_text(texts[cid] or ""), groups, cap, seed, f"{cid}|{k}"))
    st = {"to_render": len(jobs), "already_there": len(jobs_in) - len(jobs) - missing, "missing_source": missing}
    if not jobs:
        log(f"render {label}: nothing to do ({st})")
        return st
    t0 = time.time()
    dst.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex, open(dst / "render_log.jsonl", "a", encoding="utf-8") as fh:
        for i, r in enumerate(ex.map(job, jobs, chunksize=2), 1):
            fh.write(json.dumps(r) + "\n")
            if i % 500 == 0 or i == len(jobs):
                log(f"render {label}: {i}/{len(jobs)} samples ({time.time() - t0:.0f} s)")
    st["seconds"] = round(time.time() - t0, 1)
    return st


def evaluate_dir(run_dir: Path, items: list[str], profile: str, ckpt_hash: str, log_file: Path) -> dict:
    """generator_eval on run_dir (its <clip>/<k>.wav), skipped when results/run_report.json exists."""
    from bench.evaluate import eval_env
    rep = run_dir / "results" / "run_report.json"
    if rep.exists():
        log(f"eval {run_dir.name}: done earlier, skipped")
        return json.loads(rep.read_text())
    items_file = run_dir / "items.txt"
    items_file.write_text("\n".join(items) + "\n")
    cmd = [str(paths.MAIN_PY), "cli.py", "run", "--run-dir", str(run_dir), "--mode", "eval", "--profile", profile,
           "--items", str(items_file), "--ckpt-hash", ckpt_hash]
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log(f"eval {run_dir.name}: {len(items)} items (log {log_file})")
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.run(cmd, cwd=str(paths.EVAL), env=eval_env(), stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not rep.exists():
        raise SystemExit(f"eval of {run_dir} failed (exit {rc}); see {log_file}")
    r = json.loads(rep.read_text())
    log(f"eval {run_dir.name}: points {r.get('points')}")
    return r
