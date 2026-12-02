#!/usr/bin/env python3
"""Evaluate one or more generators on the same items: render -> DSP stage -> generator_eval -> comparison.

Per generator NAME (OUT/<NAME>/):
  raw/<item>/<k>.wav     repro/gen/render.py: k samples per item, fixed seeds, NFE 32, CFG 2, rescale 0.7, fp32
  dsp/<item>/<k>.wav     repro/gen/dsp_stage.py: the shipped DSP post-stage (part of the generator system)
  <scored>/results/      generator_eval (repro/gen/geneval_run.py run --mode eval), scored = dsp (or raw with --no-dsp)
Then repro/gen/compare.py writes OUT/comparison.{md,json} and OUT/per_item.csv.
Every stage skips work already done, so rerunning the same command resumes.

    rime_grpo/.venv/bin/python repro/gen/evaluate_generators.py --generator g1=release/generator_g1_mapv2 \
        --generator g2=release/generator_g2_combined --items items.jsonl --out OUT [--k 10] [--profile dev] [--gpu 1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
HERE = Path(__file__).resolve().parent


def sh(cmd: list[str], env: dict, log: Path) -> None:
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.run(cmd, env=env, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = "".join(open(log, encoding="utf-8").readlines()[-25:])
        raise SystemExit(f"failed (exit {rc}): {' '.join(cmd[:4])} ...; log {log}\n{tail}")
    print(f"    done in {time.time() - t0:.0f} s", flush=True)


def weights_hash(d: Path) -> str:
    d = Path(d)
    if (d / "SHA256SUMS").is_file():
        for line in (d / "SHA256SUMS").read_text().splitlines():
            h, name = line.split(None, 1)
            if name.strip().lstrip("*") == "ema.pt":
                return h
    for f in (d / "ema.pt", d / "generator_train.pt"):
        if f.is_file():
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 24), b""):
                    h.update(b)
            return h.hexdigest()
    return "unknown"


def complete(d: Path, items: list[dict], k: int) -> bool:
    return all((d / i["item_id"] / f"{j}.wav").is_file() for i in items for j in range(k))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", action="append", required=True, metavar="NAME=DIR | DIR")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--profile", default="dev", choices=["dev", "dev1", "full", "nojudge", "smoke"])
    ap.add_argument("--no-dsp", action="store_true", help="score the raw samples (ablation; the system has DSP)")
    ap.add_argument("--gpu", default=os.environ.get("GPU", "0"))
    ap.add_argument("--budget", type=float, default=None, help="judge budget in USD per generator")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    items_path = Path(a.items).resolve()
    items = [json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()]
    gens = []
    for spec in a.generator:
        name, path = spec.split("=", 1) if "=" in spec else (Path(spec).name, spec)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in [g[0] for g in gens]:
            raise SystemExit(f"bad or duplicate generator name {name!r}")
        gens.append((name, Path(path).resolve()))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), PYTHONUNBUFFERED="1")
    stage = "raw" if a.no_dsp else "dsp"
    info = {"items": str(items_path), "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
            "n_items": len(items), "k": a.k, "profile": a.profile, "scored": stage, "gpu": a.gpu,
            "generators": {}}
    for name, path in gens:
        d = out / name
        d.mkdir(exist_ok=True)
        log = d / "eval.log"
        print(f"== {name}: {path}", flush=True)
        if not complete(d / "raw", items, a.k):
            print(f"  render {len(items)} items x {a.k}", flush=True)
            sh([PY, str(HERE / "render.py"), "--generator", str(path), "--items", str(items_path),
                "--out", str(d / "raw"), "--k", str(a.k), "--workdir", str(out / "_merged")], env, log)
        if stage == "dsp" and not complete(d / "dsp", items, a.k):
            print("  DSP stage", flush=True)
            sh([PY, str(HERE / "dsp_stage.py"), "--src", str(d / "raw"), "--items", str(items_path),
                "--out", str(d / "dsp"), "--k", str(a.k)], env, log)
        rep = d / stage / "results" / "run_report.json"
        prev = json.loads(rep.read_text()) if rep.is_file() else None
        if not prev or prev.get("profile") != a.profile or prev.get("status") != "complete":
            print(f"  score ({a.profile})", flush=True)
            cmd = [PY, str(HERE / "geneval_run.py"), "run", "--run-dir", str(d / stage), "--mode", "eval",
                   "--profile", a.profile, "--jsonl", str(items_path), "--ckpt-hash", weights_hash(path)]
            if a.budget is not None:
                cmd += ["--budget", str(a.budget)]
            sh(cmd, env, log)
        info["generators"][name] = {"path": str(path), "weights_sha256": weights_hash(path),
                                    "results": str(d / stage / "results")}
    (out / "eval_info.json").write_text(json.dumps(info, indent=1))
    sh([PY, str(HERE / "compare.py"), "--out", str(out)], env, out / "compare.log")
    print((out / "comparison.md").read_text(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
