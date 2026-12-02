#!/usr/bin/env python3
"""Link the data and models YOU downloaded (any paths) into the places the team's code reads them from.

    python repro/link_paths.py [--env repro/paths.env] [--check] [--quiet]

Paths come from the environment, else from the env file (default: $RIME_PATHS, else repro/paths.env; template
repro/paths.example.env). For every path that is given:
  - it must exist (else: error);
  - the in-repository location gets a symlink to it. If that location already holds the SAME file/folder, nothing
    happens; if it holds something ELSE that is not a symlink, the script stops (it never moves or deletes your data).
Nothing given = nothing changes (a checkout that already has the data in place keeps working).
Writes repro/_work/paths_resolved.json (what is linked where) and prints the model paths as shell assignments with
--print-models (used by the wrapper scripts).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GEN = "generator_map_v2_code"

# variable -> (name inside RIME_DATA_ROOT, in-repository location, kind)
DATA = {
    "RIME_DATASET_22K": ("dataset_22k.sqlite", "dataset_22k.sqlite", "file"),
    "RIME_SAMPLE_10K": ("sample_10k.txt", "rime_grpo/sample_10k.txt", "file"),
    "RIME_SAMPLE_20K": ("sample_20k.txt", "rime_grpo/sample_20k.txt", "file"),
    "RIME_QA_ANCHORS": ("qa_anchors.zip", "rime_grpo/qa_anchors.zip", "file"),
    "RIME_FEATURES_DB": ("features.sqlite", "rime_grpo/dataset/features.sqlite", "file"),
    "RIME_PIPELINE_DB": ("pipeline.sqlite", "rime_grpo/dataset/pipeline.sqlite", "file"),
    "RIME_AUDIO_DIR": ("audio", "rime_grpo/data/audio", "dir"),
    "RIME_GEN_TRAIN_DATA": (None, f"{GEN}/data/train_25k", "dir"),
}
# public models: sub-folder of RIME_PUBLIC_MODELS -> in-repository location (= repro/gen/fetch_public_models.py)
PUBLIC = {
    "spring_f5": f"{GEN}/generator_f5/models/SPRING_F5",
    "vocos": f"{GEN}/generator_f5/models/vocos-mel-24khz",
    "indic_parler_tts": f"{GEN}/generator_benchmark/models/indic-parler-tts",
    "flan_t5_tokenizer": f"{GEN}/generator_benchmark/models/flan-t5-tokenizer",
    "indicconformer": f"{GEN}/generator_eval/models/indic-conformer-600m-multilingual",
    "ecapa": f"{GEN}/generator_eval/models/spkrec-ecapa-voxceleb",
    "mhubert": f"{GEN}/generator_eval/models/mHuBERT-147",
    "qwen_omni_judge": f"{GEN}/generator_eval/models/Qwen2.5-Omni-7B",
}
MODELS = ("RIME_C1", "RIME_C2", "RIME_G1", "RIME_G2", "RIME_MOSS_BASE")
OTHER = ("RIME_DATA_ROOT", "RIME_SFT_TRAIN_TX", "RIME_PUBLIC_MODELS", "RIME_RELEASE_DIR", "RIME_RUBRIC_EXAMPLE")


def read_env_file(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = os.path.expanduser(v.strip().strip('"').strip("'"))
    return out


def settings(env_file: str | None) -> dict[str, str]:
    f = Path(env_file or os.environ.get("RIME_PATHS") or REPO / "repro" / "paths.env")
    vals = read_env_file(f) if f.is_file() else {}
    known = set(DATA) | set(MODELS) | set(OTHER)
    bad = sorted(set(vals) - known)
    if bad:
        raise SystemExit(f"{f}: unknown variable(s) {bad} (see repro/paths.example.env)")
    for k in known:                                  # the environment wins over the file
        if os.environ.get(k):
            vals[k] = os.environ[k]
    return {k: v for k, v in vals.items() if v}


def link(src: Path, dst: Path, kind: str, check: bool, log) -> str:
    src = src.resolve()
    if not (src.is_dir() if kind == "dir" else src.is_file()):
        raise SystemExit(f"not found: {src} (expected a {kind})")
    if dst.is_symlink():
        if dst.resolve() == src:
            return "linked"
        if not check:
            dst.unlink()
    elif dst.exists():
        if dst.resolve() == src or os.path.samefile(dst, src):
            return "in place"
        raise SystemExit(f"{dst} already holds other data (not a symlink); move it away or leave the variable empty")
    if check:
        return "would link"
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst, target_is_directory=(kind == "dir"))
    log(f"linked {dst.relative_to(REPO)} -> {src}")
    return "linked"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", help="env file (default $RIME_PATHS, else repro/paths.env)")
    ap.add_argument("--check", action="store_true", help="only report, change nothing")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--print-models", action="store_true", help="print the model paths as shell assignments")
    a = ap.parse_args()
    log = (lambda m: None) if a.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    s = settings(a.env)
    done = {}
    root = Path(s["RIME_DATA_ROOT"]) if "RIME_DATA_ROOT" in s else None
    if root and not root.is_dir():
        raise SystemExit(f"RIME_DATA_ROOT={root} is not a folder")
    for var, (name, rel, kind) in DATA.items():
        src = s.get(var) or (str(root / name) if root and name and (root / name).exists() else None)
        if src:
            done[var] = {"src": str(Path(src).resolve()), "at": rel, "state": link(Path(src), REPO / rel, kind, a.check, log)}
    # the 22k claims DB: the ZIP at the top level, unzipped once, and the name the captioner evaluator expects
    if "RIME_DATASET_22K" in done and not a.check:
        zp, ex = REPO / "dataset_22k.sqlite", REPO / "dataset_22k" / "dataset_22k.sqlite"
        if zipfile.is_zipfile(zp) and not ex.exists():
            log(f"unzipping {zp.name} -> dataset_22k/ (once)")
            with zipfile.ZipFile(zp) as z:
                z.extractall(REPO / "dataset_22k")
        ev = REPO / "rime_grpo" / "dataset_22k_sqlite.zip"
        if not ev.exists() and not ev.is_symlink():
            os.symlink("../dataset_22k.sqlite", ev)
    if "RIME_PUBLIC_MODELS" in s:
        pm = Path(s["RIME_PUBLIC_MODELS"])
        for name, rel in PUBLIC.items():
            if (pm / name).is_dir():
                done[f"public:{name}"] = {"src": str((pm / name).resolve()), "at": rel,
                                          "state": link(pm / name, REPO / rel, "dir", a.check, log)}
            else:
                log(f"RIME_PUBLIC_MODELS has no {name}/ (repro/setup_envs.sh generator-models downloads it)")
    # the loop and the generator scripts read DurNet from the code tree: take it from g1 when it is not there
    if "RIME_G1" in s and (Path(s["RIME_G1"]) / "duration.pt").is_file():
        dur = REPO / GEN / "generator_f5" / "checkpoints" / "f5_v1" / "duration.pt"
        done["duration.pt"] = {"src": str((Path(s["RIME_G1"]) / "duration.pt").resolve()), "at": str(dur.relative_to(REPO)),
                               "state": "in place" if dur.exists() and not dur.is_symlink() else
                               link(Path(s["RIME_G1"]) / "duration.pt", dur, "file", a.check, log)}
    for var in MODELS:
        if var in s:
            p = Path(s[var])
            if not p.is_dir():
                raise SystemExit(f"{var}={p}: not a folder")
            done[var] = {"src": str(p.resolve()), "state": "model path (passed to the scripts)"}
    if "RIME_RUBRIC_EXAMPLE" in s and not (Path(s["RIME_RUBRIC_EXAMPLE"]) / "expected").is_dir():
        raise SystemExit(f"RIME_RUBRIC_EXAMPLE={s['RIME_RUBRIC_EXAMPLE']}: not the example_run_c1_200 folder of "
                         "evaluation.zip (no expected/ inside)")
    for var in ("RIME_SFT_TRAIN_TX", "RIME_RELEASE_DIR", "RIME_RUBRIC_EXAMPLE"):
        if var in s:
            done[var] = {"src": str(Path(s[var]).resolve())}
    if not a.check:
        w = REPO / "repro" / "_work"
        w.mkdir(parents=True, exist_ok=True)
        (w / "paths_resolved.json").write_text(json.dumps(done, indent=1))
    if a.print_models:
        for var in (*MODELS, "RIME_SFT_TRAIN_TX", "RIME_RELEASE_DIR", "RIME_RUBRIC_EXAMPLE"):
            if var in done:
                print(f"{var}={json.dumps(done[var]['src'])}")
    elif not a.quiet:
        for k, v in done.items():
            print(f"{k:22s} {v.get('state', ''):12s} {v['src']}" + (f"  ->  {v['at']}" if "at" in v else ""))
        if not done:
            print("no paths given (repro/paths.env or RIME_* variables): using what is already in the repository")
    return 0


if __name__ == "__main__":
    sys.exit(main())
