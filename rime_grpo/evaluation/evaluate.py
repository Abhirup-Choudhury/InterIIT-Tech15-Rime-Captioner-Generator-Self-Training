#!/usr/bin/env python3
"""Round 1 vs round 1 + GRPO LoRA vs round 1 + DPO LoRA, scored with the team's rubric v3.0.0, on N random held-out
clips. One GPU; the models caption one after another (a fresh vLLM process each) on the same clips.

One command on the pod:

    .venv/bin/python evaluation/evaluate.py                          # round1, grpo_run6k, dpo_epoch1_step526; GPU 0
    .venv/bin/python evaluation/evaluate.py --clips 64 --seed 2026 --gpu 0
    .venv/bin/python evaluation/evaluate.py --redo convert           # rerun one stage (and every later one)
    .venv/bin/python evaluation/evaluate.py --adapter grpo_run6k=evaluation/adapters/grpo_run6k   # other adapter set

Adapters live in evaluation/adapters/<key>/ (adapter_model.safetensors + adapter_config.json; optional
config.resolved.yaml and train_clips.jsonl of the training run, used to leave its training clips out).

Merged models (no adapters, no round-1 base): give each model as a merged HF folder; the first one is the reference
of the paired comparison, and the held-out clips are those outside --exclude-clips (default sample_10k.txt):

    .venv/bin/python evaluation/evaluate.py --model c1=/path/captioner_c1 --model c2=/path/captioner_c2

Other commands:
    python evaluation/evaluate.py extract-truth      # CPU: dataset_22k_sqlite.zip + features.sqlite -> ground_truth/
    python evaluation/evaluate.py selftest           # CPU, no GPU, no API: truth + rubric wiring (teacher row only)

Stages of `run` (each is skipped when already done, so the same command resumes after a failure):
  preflight  GPU, model, adapters (LoRA keys checked against the base checkpoint on the CPU), truth, API key; the
             rubric package reproduces its reference run (verify_reproduce)
  sample     N clips of the ground truth that no adapter trained on (union over the adapter folders of
             train_clips.jsonl, else the sample list in config.resolved.yaml), seeded -> truth_input/clips.jsonl
  prompts    the training prompt (rime_grpo.data.prompts: round-1 system prompt + MEASURED user block)
  captions   one model at a time on the GPU, vLLM, greedy, max_new_tokens of the run; an adapter process merges its
             LoRA into vLLM's weights in memory (W + B A * alpha/r, as the trainer's weight sync) and checks it
             changed the output; a model already captioned is kept on resume
  convert    the rubric's frozen converter (code/converter/convert.py, OpenRouter, ~$0.0005 per description)
  rubric     build_gt + score_all + export_facts (code/rubric_v3), lexical judge by default
  compare    every adapter vs round 1 and adapter vs adapter, paired per clip (bootstrap CI, wins/losses,
             Wilcoxon-Holm), per type, length, claims
  package    run_info.json, timing.jsonl, evaluation/results/<tag>.tar.gz

Everything a run writes is in evaluation/results/<models>_n<N>_s<seed>/ (a few MB; pull it with scp/rsync, or
the .tar.gz next to it). The OpenRouter key comes from OPENROUTER_API_KEY or the repo .env and is never printed.
Ground truth (evaluation/ground_truth/clips_22k.jsonl.gz): measurements A + metadata from dataset/features.sqlite and
the teacher's schema-3.2 claims from dataset_22k.sqlite, built with the rubric's own adapter (data.sources); identical
to the rubric's reference truth on its 200 clips (DSP pass B, which needs td/measure.py, is not included).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tarfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import NoReturn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUBRIC_PKG = HERE / "rubric_scorer"
RUBRIC_CODE = RUBRIC_PKG / "code" / "rubric_v3"
CONVERTER = RUBRIC_PKG / "code" / "converter"
# the rubric's reference run (200 clips) ships in evaluation.zip, not with the code; when given (RIME_RUBRIC_EXAMPLE =
# its example_run_c1_200/ folder) extract-truth checks the rebuilt truth against it, else that parity check is skipped
REF_TRUTH = Path(os.environ.get("RIME_RUBRIC_EXAMPLE") or RUBRIC_PKG / "example_run_c1_200") / "truth_input" / "clips.jsonl"
GT_DIR = HERE / "ground_truth"
GT_FILE = GT_DIR / "clips_22k.jsonl.gz"
RESULTS = HERE / "results"
ADAPTERS_DIR = HERE / "adapters"
DEFAULT_ADAPTERS = {"grpo_run6k": ADAPTERS_DIR / "grpo_run6k",               # order = order of captioning + tables
                    "dpo_epoch1_step526": ADAPTERS_DIR / "dpo_epoch1_step526"}
ZIP_22K = ROOT / "dataset_22k_sqlite.zip"
FEATURES = ROOT / "dataset" / "features.sqlite"
AUDIO = ROOT / "data" / "audio"
SAMPLE_FILES = {"10k": "sample_10k.txt", "20k": "sample_20k.txt"}
TRUTH_TIMESTAMP = "2026-12-01T00:00:00Z"        # fixed, so build_gt output is reproducible
BASE_KEY = "round1"
STAGES = ["preflight", "sample", "prompts", "captions", "convert", "rubric", "compare", "package"]
_LOG = {"fh": None}


# ------------------------------------------------------------------------------------------------------ helpers
def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG["fh"]:
        _LOG["fh"].write(line + "\n")
        _LOG["fh"].flush()


def die(msg: str) -> NoReturn:
    log("ERROR: " + msg)
    raise SystemExit(1)


def read_jsonl(path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_json(obj, path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path, n: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def ro(path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)


def load_yaml(path) -> dict:
    import yaml
    return yaml.safe_load(open(path, encoding="utf-8"))


def tail(path, n: int = 40) -> str:
    try:
        return "".join(open(path, encoding="utf-8", errors="replace").readlines()[-n:])
    except OSError:
        return "(no log)"


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:]
            if line.startswith("OPENROUTER_API_KEY") and "=" in line:
                return line.split("=", 1)[1].strip().strip("'\"")
    return ""


# ------------------------------------------------------------------------------------------- ground truth (CPU)
def open_22k(zip_path: Path) -> sqlite3.Connection:
    """dataset_22k.sqlite read from the zip into memory (nothing is extracted to disk). The file is in WAL mode;
    header bytes 18/19 are set to the rollback-journal value in the in-memory copy so sqlite can deserialize it."""
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".sqlite")]
        if len(names) != 1:
            die(f"{zip_path.name}: expected one .sqlite member, found {names}")
        b = bytearray(z.read(names[0]))
    if b[18] == 2 and b[19] == 2:
        b[18] = b[19] = 1
    con = sqlite3.connect(":memory:")
    con.deserialize(bytes(b))
    return con


def build_canonical(ids: list[str], feat: sqlite3.Connection, teacher: dict[str, tuple[str, str]]) -> list[dict]:
    """Canonical clips (rubric data/sources.py format) through the rubric's own rime22k adapter."""
    if str(RUBRIC_CODE) not in sys.path:
        sys.path.insert(0, str(RUBRIC_CODE))
    from data.sources import adapt_team_rows      # evaluation/rubric_scorer/code/rubric_v3/data/sources.py
    feat.row_factory = sqlite3.Row
    out = []
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        q = ",".join("?" * len(chunk))
        man = [dict(r) for r in feat.execute(
            f"select clip_id, language, gender, age_group, scenario, duration_s, transcript from clips "
            f"where clip_id in ({q})", chunk)]
        for m in man:
            m["audio_path"] = f"data/audio/{m['clip_id']}.flac"        # relative to the repo; made absolute at run time
        dsp = [dict(r) for r in feat.execute(f"select * from measurements where clip_id in ({q})", chunk)]
        seg, pau = {}, {c: [] for c in chunk}                          # every clip has a pauses row, maybe empty
        for r in feat.execute(f"select * from segments where clip_id in ({q}) order by clip_id, idx", chunk):
            seg.setdefault(r["clip_id"], []).append(dict(r))
        for r in feat.execute(f"select * from pauses where clip_id in ({q}) order by clip_id, idx", chunk):
            pau[r["clip_id"]].append(dict(r))
        gt = [{"clip_id": c, "description": teacher[c][0], "claims_json": teacher[c][1]} for c in chunk if c in teacher]
        out += adapt_team_rows(man, dsp, [{"clip_id": k, "segments": v} for k, v in seg.items()],
                               [{"clip_id": k, "pauses": v} for k, v in pau.items()], gt, None)
    return out


def cmd_extract_truth(a) -> int:
    t0 = time.perf_counter()
    for p in (ZIP_22K, FEATURES):
        if not p.is_file():
            die(f"missing {p}")
    log(f"reading {ZIP_22K.name} (in memory) ...")
    con = open_22k(ZIP_22K)
    rows = con.execute("select clip_id, description, claims_json from status "
                       "where status = 'done' and claims_json is not null").fetchall()
    teacher = {}
    for cid, desc, cj in rows:
        d = json.loads(cj)
        if d.get("schema_version") != "3.2":
            die(f"{cid}: claims schema {d.get('schema_version')}, expected 3.2")
        teacher[cid] = (desc or "", cj)
    n_status = dict(con.execute("select status, count(*) from status group by status").fetchall())
    log(f"dataset_22k: {len(teacher)} clips with schema-3.2 teacher claims ({n_status})")
    feat = ro(FEATURES)
    have = {r[0] for r in feat.execute("select clip_id from measurements")}
    ids = sorted(c for c in teacher if c in have)
    no_feat = sorted(c for c in teacher if c not in have)
    clips = build_canonical(ids, feat, teacher)
    by_id = {c["clip_id"]: c for c in clips}

    # parity: the rubric's reference truth (200 clips) without its DSP pass B and wav path must be rebuilt exactly
    ref = read_jsonl(REF_TRUTH) if REF_TRUTH.is_file() else []
    if not ref:
        log("parity with the rubric reference truth: SKIPPED (example_run_c1_200/ from evaluation.zip not given; "
            "set RIME_RUBRIC_EXAMPLE)")
    same, differ = 0, []
    for r in ref:
        r = json.loads(json.dumps(r))
        r["measurements"].pop("B", None)
        r.pop("wav", None)
        c = dict(by_id.get(r["clip_id"]) or {})
        c.pop("wav", None)
        if c == r:
            same += 1
        else:
            keys = sorted(k for k in set(r) | set(c) if r.get(k) != c.get(k))
            differ.append({"clip_id": r["clip_id"], "fields": keys})
    if ref:
        log(f"parity with the rubric reference truth: {same}/{len(ref)} identical")
    if differ:
        for d in differ[:10]:
            log(f"  differs: {d}")
        die("the rebuilt truth differs from the rubric's reference truth; not writing ground_truth/")

    GT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = GT_FILE.with_name(GT_FILE.name + ".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for c in sorted(clips, key=lambda c: c["clip_id"]):
            gz.write((json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    tmp.replace(GT_FILE)
    st = FEATURES.stat()
    info = {"n_clips": len(clips), "dataset_22k_status": n_status, "teacher_without_features": no_feat,
            "with_pauses_row": len(clips), "dsp_pass_B": "not included (td/measure.py not available)",
            "sources": {"dataset_22k_zip": ZIP_22K.name, "dataset_22k_zip_sha256": sha256_file(ZIP_22K),
                        "features_sqlite": {"size": st.st_size, "mtime": st.st_mtime},
                        "adapter": "rubric_v3 data.sources.adapt_team_rows"},
            "parity_vs_reference_truth": ({"checked": len(ref), "identical": same} if ref else
                                          "skipped: example_run_c1_200/ (evaluation.zip) not given"),
            "file": GT_FILE.name, "file_sha256": sha256_file(GT_FILE),
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.perf_counter() - t0, 1)}
    write_json(info, GT_DIR / "info.json")
    log(f"wrote {GT_FILE.relative_to(ROOT)} ({GT_FILE.stat().st_size / 1e6:.1f} MB, {len(clips)} clips) + info.json")
    return 0


# -------------------------------------------------------------------------------------------------- adapters
def resolve_adapters(a) -> dict[str, dict]:
    """key -> {dir, cfg}. Default: DEFAULT_ADAPTERS; `--adapter KEY=PATH` (repeatable) replaces the whole list."""
    pairs = {}
    for spec in a.adapter:
        if "=" not in spec:
            die(f"--adapter takes KEY=PATH, got {spec!r}")
        k, p = spec.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", k) or k == BASE_KEY or k in pairs:
            die(f"--adapter key {k!r}: use letters, digits, _ . -, unique, not {BASE_KEY!r}")
        pairs[k] = Path(p) if Path(p).is_absolute() else ROOT / p
    pairs = pairs or dict(DEFAULT_ADAPTERS)
    out = {}
    for k, d in pairs.items():
        d = d.resolve()
        cfg_path = d / "config.resolved.yaml"
        out[k] = {"dir": d, "cfg": load_yaml(cfg_path) if cfg_path.is_file() else {}}
    return out


def training_exclusion(adapters: dict[str, dict]) -> tuple[set[str], dict[str, str]]:
    """Union of the clips each adapter trained on: its train_clips.jsonl, else the whole sample list named in its
    config.resolved.yaml. An adapter folder with neither (the DPO adapter) is noted; per the user it trained on the
    GRPO run's clips, which the union already covers."""
    excl, src = set(), {}
    for k, A in adapters.items():
        tc = A["dir"] / "train_clips.jsonl"
        sample = (A["cfg"].get("data") or {}).get("sample")
        if tc.is_file():
            excl |= {r["clip_id"] for r in read_jsonl(tc)}
            src[k] = str(tc.relative_to(ROOT)) if tc.is_relative_to(ROOT) else str(tc)
        elif sample in SAMPLE_FILES:
            excl |= set((ROOT / SAMPLE_FILES[sample]).read_text().split())
            src[k] = f"whole {SAMPLE_FILES[sample]} (from config.resolved.yaml; no train_clips.jsonl)"
        else:
            src[k] = "no training-clip info in its folder (trained on the GRPO run's clips, per the user)"
    if not excl:
        die("no adapter folder says which clips it trained on (train_clips.jsonl or config.resolved.yaml): "
            "cannot pick held-out clips")
    return excl, src


def adapter_modules(adapter_dir: Path) -> dict[str, set[str]]:
    """module -> {"A", "B"} from the safetensors header only (no tensor is read)."""
    with open(adapter_dir / "adapter_model.safetensors", "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    mods: dict[str, set[str]] = {}
    for k in hdr:
        if k == "__metadata__":
            continue
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", k)
        if not m:
            die(f"{adapter_dir.name}: unexpected adapter key {k}")
        mods.setdefault(m.group(1), set()).add(m.group(2))
    return mods


def check_adapter(key: str, adapter_dir: Path, base: Path) -> dict:
    """CPU check before any GPU time: files, LoRA type, every A has its B, every module is in the base checkpoint."""
    for p in (adapter_dir / "adapter_config.json", adapter_dir / "adapter_model.safetensors"):
        if not p.is_file():
            die(f"adapter {key}: missing {p}")
    ac = json.load(open(adapter_dir / "adapter_config.json"))
    if ac.get("peft_type", "LORA") != "LORA" or ac.get("use_dora") or ac.get("rank_pattern") or ac.get("alpha_pattern"):
        die(f"adapter {key}: DoRA / per-module ranks / non-LoRA is not supported by the in-memory merge")
    mods = adapter_modules(adapter_dir)
    index = json.load(open(base / "model.safetensors.index.json"))["weight_map"]
    bad_pair = [m for m, s in mods.items() if s != {"A", "B"}]
    not_in_base = [m for m in mods if f"{m}.weight" not in index]
    if bad_pair or not_in_base or not mods:
        die(f"adapter {key}: {len(mods)} modules, incomplete A/B pairs {bad_pair[:5]}, "
            f"not in the base checkpoint {not_in_base[:5]}")
    base_name = Path(str(ac.get("base_model_name_or_path") or "")).name
    if base_name and base_name != base.name:
        log(f"WARNING adapter {key}: trained on base {ac.get('base_model_name_or_path')!r}, evaluating on {base.name}")
    return {"path": str(adapter_dir), "modules": len(mods), "r": ac.get("r"), "lora_alpha": ac.get("lora_alpha"),
            "use_rslora": bool(ac.get("use_rslora")), "trained_on_base": ac.get("base_model_name_or_path"),
            "sha256": sha256_file(adapter_dir / "adapter_model.safetensors")}


def resolve_models(a) -> dict[str, Path]:
    """`--model KEY=MERGED_DIR` (repeatable): merged captioners, evaluated as they are; the first is the reference."""
    out = {}
    for spec in getattr(a, "model", None) or []:
        if "=" not in spec:
            die(f"--model takes KEY=PATH, got {spec!r}")
        k, p = spec.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", k) or k in out or k in ("teacher_gt",) or k.startswith("control"):
            die(f"--model key {k!r}: use letters, digits, _ . -, unique")
        d = (Path(p) if Path(p).is_absolute() else ROOT / p).resolve()
        if d in out.values():
            die(f"--model {k}: {d} is given twice")
        out[k] = d
    if out and a.adapter:
        die("--model (merged models) and --adapter (LoRA on --base) cannot be mixed in one run")
    return out


def exclusion_file(path: str) -> tuple[set[str], dict[str, str]]:
    """--exclude-clips FILE: clip ids (one per line, or jsonl with clip_id) that must not be evaluated on."""
    f = Path(path) if Path(path).is_absolute() else ROOT / path
    if not f.is_file():
        die(f"--exclude-clips {f}: no such file")
    if f.suffix == ".jsonl":
        ids = {r["clip_id"] for r in read_jsonl(f)}
    else:
        ids = set(f.read_text(encoding="utf-8").split())
    if not ids:
        die(f"--exclude-clips {f}: empty")
    return ids, {"exclude_clips": f"{f.relative_to(ROOT) if f.is_relative_to(ROOT) else f} "
                                  f"({len(ids)} ids, sha256 {sha256_file(f)[:16]})"}


def check_model_dir(key: str, d: Path) -> dict:
    """CPU check of a merged model folder + what identifies its weights (the shard hashes of the safetensors index
    are not in the index, so the index, the config and every shard's size are recorded; SHA256SUMS when it is there)."""
    for name in ("config.json", "model.safetensors.index.json"):
        if not (d / name).is_file():
            die(f"model {key}: {d} is not a merged model folder (missing {name})")
    if (d / "adapter_config.json").is_file():
        die(f"model {key}: {d} holds a LoRA adapter; --model takes merged models (use --base + --adapter for a LoRA)")
    shards = sorted(set(json.load(open(d / "model.safetensors.index.json"))["weight_map"].values()))
    missing = [s for s in shards if not (d / s).is_file()]
    if missing:
        die(f"model {key}: weight shards missing in {d}: {missing}")
    info = {"path": str(d), "index_sha256": sha256_file(d / "model.safetensors.index.json"),
            "config_sha256": sha256_file(d / "config.json"),
            "shards": {s: (d / s).stat().st_size for s in shards}}
    if (d / "SHA256SUMS").is_file():
        info["sha256sums_sha256"] = sha256_file(d / "SHA256SUMS")
    if (d / "MODEL_CARD.json").is_file():
        try:
            info["model_card"] = json.load(open(d / "MODEL_CARD.json", encoding="utf-8"))
        except ValueError:
            pass
    return info


# ---------------------------------------------------------------------------------------------------- stages
class Run:
    def __init__(self, a, selftest: bool = False):
        self.a = a
        self.model_dirs = resolve_models(a)              # merged-model mode when not empty
        if self.model_dirs:
            self.adapters = {}
            self.models = list(self.model_dirs)
            self.ref = self.models[0]
        else:
            self.adapters = resolve_adapters(a)
            self.models = [BASE_KEY, *self.adapters]
            self.ref = BASE_KEY
        tag = a.tag or f"{'_'.join(self.models)}_n{a.clips}_s{a.seed}"
        self.tag = ("selftest_" + tag) if selftest else tag
        self.out = RESULTS / self.tag
        self.out.mkdir(parents=True, exist_ok=True)
        _LOG["fh"] = open(self.out / "evaluate.log", "a", encoding="utf-8")
        self.state_path = self.out / "stages.json"
        self.state = json.load(open(self.state_path)) if self.state_path.is_file() else {}
        cfg = next((A["cfg"] for A in self.adapters.values() if A["cfg"]), {})    # generation lengths of the run
        rc, vc = cfg.get("rollout") or {}, cfg.get("vllm") or {}
        self.max_new_tokens = a.max_new_tokens or rc.get("max_new_tokens") or 1024
        self.max_model_len = a.max_model_len or vc.get("max_model_len") or 6144
        first = min((STAGES.index(s) for s in a.redo), default=len(STAGES))
        self.force = set(STAGES[first:])            # stages to rerun; emptied as they finish
        self.redo_requested = set(self.force)       # what --redo asked for at start (kept)

    def done(self, stage: str) -> bool:
        return stage in self.state and stage not in self.force

    def mark(self, stage: str, seconds: float, gpus: int = 0, **extra) -> None:
        self.force.discard(stage)
        self.state[stage] = {"seconds": round(seconds, 1), "gpus": gpus, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                             **extra}
        write_json(self.state, self.state_path)
        with open(self.out / "timing.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"script": "evaluation/evaluate.py", "stage": stage, "gpus": gpus,
                                "seconds": round(seconds, 1), "gpu_hours": round(seconds * gpus / 3600, 4),
                                "tag": self.tag}) + "\n")

    def stage(self, name: str, fn, gpus: int = 0) -> None:
        if self.done(name):
            log(f"[{name}] done earlier, skipped (--redo {name} to run it again)")
            return
        log(f"[{name}] ...")
        t0 = time.perf_counter()
        extra = fn() or {}
        self.mark(name, time.perf_counter() - t0, gpus, **extra)
        log(f"[{name}] finished in {time.perf_counter() - t0:.0f} s")

    # -------------------------------------------------------------------------------------------- preflight
    def preflight(self, need_gpu: bool = True, need_key: bool = True) -> dict:
        info = {}
        if not GT_FILE.is_file():
            die(f"{GT_FILE.relative_to(ROOT)} missing: run `python evaluation/evaluate.py extract-truth` "
                f"(needs dataset_22k_sqlite.zip + dataset/features.sqlite)")
        for p in (RUBRIC_CODE, CONVERTER, FEATURES, AUDIO):
            if not p.exists():
                die(f"missing {p}")
        base = ROOT / self.a.base
        have_base = (base / "config.json").is_file() and (base / "model.safetensors.index.json").is_file()
        if self.model_dirs:
            have_base = False
            info["models"] = {}
            for k, d in self.model_dirs.items():
                info["models"][k] = check_model_dir(k, d)
                log(f"model {k}: merged folder {d} ({len(info['models'][k]['shards'])} weight shards, "
                    f"{sum(info['models'][k]['shards'].values()) / 1e9:.1f} GB)")
        elif need_gpu and not have_base:
            die(f"missing the base model {base} (config.json + model.safetensors.index.json)")
        if have_base:                               # CPU only (safetensors headers): also runs in the selftest
            info["adapters"] = {}
            for k, A in self.adapters.items():
                info["adapters"][k] = check_adapter(k, A["dir"], base)
                d = info["adapters"][k]
                log(f"adapter {k}: {d['modules']} LoRA modules, r={d['r']} alpha={d['lora_alpha']}, all in the base "
                    f"checkpoint ({A['dir'].relative_to(ROOT) if A['dir'].is_relative_to(ROOT) else A['dir']})")
            info["base"] = {"path": str(base), "index_sha256": sha256_file(base / "model.safetensors.index.json"),
                            "config_sha256": sha256_file(base / "config.json")}
        elif not self.model_dirs:
            log(f"base model {base} not here: adapter key check skipped")
        if need_gpu:
            try:
                smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     timeout=60).stdout
            except (OSError, subprocess.SubprocessError) as e:
                die(f"nvidia-smi failed: {e}")
            lines = [ln.strip() for ln in smi.splitlines() if ln.strip()]
            row = next((ln for ln in lines if ln.split(",")[0].strip() == str(self.a.gpu)), None)
            if row is None:
                die(f"GPU {self.a.gpu} not found; nvidia-smi shows {lines}")
            info["gpu"] = row
            log(f"GPU (all {len(self.models)} models, one after another): {row} (MiB total, used)")
            try:
                used = float(row.split(",")[3])
                if used > 2048:
                    log(f"WARNING GPU {self.a.gpu} already has {used:.0f} MiB in use; vLLM may not fit "
                        f"(--gpu-mem {self.a.gpu_mem})")
            except (IndexError, ValueError):
                pass
        if need_key and not load_api_key():
            die("OPENROUTER_API_KEY is not set and not in the repo .env (the converter needs it)")
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < 2:
            die(f"only {free:.1f} GB free on the disk")
        info["disk_free_gb"] = round(free, 1)
        example = REF_TRUTH.parent.parent                    # example_run_c1_200/ (evaluation.zip)
        if self.a.verify_rubric and not (example / "expected").is_dir():
            log("rubric self-check: SKIPPED (the reference run example_run_c1_200/ ships in evaluation.zip; set "
                "RIME_RUBRIC_EXAMPLE to run it, or use repro/check_rubric.py)")
            info["verify_reproduce"] = "SKIPPED: reference run not given"
        elif self.a.verify_rubric:
            log("rubric self-check: verify_reproduce.py (63 tests + the reference C1 run, CPU, ~2 min) ...")
            p = subprocess.run([sys.executable, "verify_reproduce.py"], cwd=RUBRIC_PKG, capture_output=True,
                               text=True, encoding="utf-8", errors="replace",
                               env=dict(os.environ, PYTHONIOENCODING="utf-8", RUBRIC_EXAMPLE_RUN=str(example)))
            (self.out / "verify_reproduce.log").write_text(p.stdout + p.stderr, encoding="utf-8")
            if p.returncode != 0 or "REPRODUCED: identical" not in p.stdout:
                die("the rubric package does not reproduce its reference run here; see verify_reproduce.log:\n"
                    + (p.stdout + p.stderr)[-2500:])
            log("rubric self-check: REPRODUCED (identical to the reference run)")
            info["verify_reproduce"] = "REPRODUCED"
        write_json(info, self.out / "preflight.json")
        return {}

    # ----------------------------------------------------------------------------------------------- sample
    def sample(self) -> dict:
        gt = read_jsonl(GT_FILE)
        ex_file = getattr(self.a, "exclude_clips", "") or ("sample_10k.txt" if self.model_dirs else "")
        excl, src = exclusion_file(ex_file) if ex_file else training_exclusion(self.adapters)
        for k, s in src.items():
            log(f"training clips of {k}: {s}")
        feat = ro(FEATURES)
        has_meas = {r[0] for r in feat.execute("select clip_id from measurements where measure_json is not null")}
        cands, n_trained, n_noaudio = [], 0, 0
        for c in gt:
            cid = c["clip_id"]
            if cid in excl:
                n_trained += 1
            elif not (AUDIO / f"{cid}.flac").is_file() or cid not in has_meas:
                n_noaudio += 1
            else:
                cands.append(cid)
        cands.sort()
        if len(cands) < self.a.clips:
            die(f"only {len(cands)} candidate clips for {self.a.clips}")
        pick = sorted(random.Random(self.a.seed).sample(cands, self.a.clips))
        by_id = {c["clip_id"]: c for c in gt}
        truth = []
        for cid in pick:
            c = json.loads(json.dumps(by_id[cid]))
            c["wav"] = str((ROOT / c["wav"]).resolve()) if c.get("wav") else None
            truth.append(c)
        (self.out / "truth_input").mkdir(exist_ok=True)
        with open(self.out / "truth_input" / "clips.jsonl", "w", encoding="utf-8") as f:
            for c in truth:
                f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
        langs = {}
        for c in truth:
            langs[c["language"]] = langs.get(c["language"], 0) + 1
        info = {"seed": self.a.seed, "n": len(pick), "ground_truth_clips": len(gt), "excluded_trained": n_trained,
                "exclusion_source": src, "excluded_no_audio_or_features": n_noaudio, "candidates": len(cands),
                "languages": langs, "duration_s_mean": round(statistics.fmean(c["duration"] for c in truth), 2),
                "clip_ids": pick}
        write_json(info, self.out / "sample.json")
        (self.out / "clips.txt").write_text("\n".join(pick) + "\n", encoding="utf-8")
        log(f"sampled {len(pick)} of {len(cands)} candidates (excluded {n_trained} clips an adapter trained on; "
            f"{n_noaudio} without audio/features); languages {langs}")
        return {"candidates": len(cands)}

    # ---------------------------------------------------------------------------------------------- prompts
    def prompts(self) -> dict:
        sys.path.insert(0, str(ROOT))
        from rime_grpo.data import prompts as R1P      # the training prompt (round-1 code, read-only)
        pick = json.load(open(self.out / "sample.json"))["clip_ids"]
        feat = ro(FEATURES)
        rows = []
        for cid in pick:
            lang, mj = feat.execute("select c.language, m.measure_json from clips c join measurements m "
                                    "using (clip_id) where c.clip_id = ?", (cid,)).fetchone()
            user = R1P.user_prompt(cid, lang, mj)
            rows.append({"clip_id": cid, "language": lang, "user": user, "sha": sha_text(user)})
        system = R1P.system_prompt()
        (self.out / "system_prompt.txt").write_text(system, encoding="utf-8")
        write_jsonl(rows, self.out / "prompts.jsonl")
        log(f"prompts: {len(rows)} user prompts, system prompt {len(system)} chars (sha {sha_text(system)})")
        return {"system_sha": sha_text(system)}

    # --------------------------------------------------------------------------------------------- captions
    def captions(self) -> dict:
        cap = self.out / "captions"
        cap.mkdir(exist_ok=True)
        n = self.a.clips
        # one model at a time on the one GPU, each in a fresh process: the GPU is fully released in between and every
        # adapter is merged into untouched round-1 weights
        for i, key in enumerate(self.models):
            f = cap / f"{key}.jsonl"
            # a model finished in an earlier, partly failed attempt is kept (unless --redo asked for new captions)
            if "captions" not in self.redo_requested and f.is_file() and len(read_jsonl(f)) == n \
                    and (cap / f"{key}.info.json").is_file():
                log(f"captions {key}: already complete from an earlier attempt, kept")
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.a.gpu), PYTHONIOENCODING="utf-8",
                       PYTHONUNBUFFERED="1")
            cmd = [sys.executable, str(Path(__file__).resolve()), "_gen", "--out", str(self.out), "--key", key,
                   "--base", str(self.model_dirs[key]) if self.model_dirs else self.a.base,
                   "--gpu-mem", str(self.a.gpu_mem), "--max-new-tokens",
                   str(self.max_new_tokens), "--max-model-len", str(self.max_model_len), "--seed", str(self.a.seed),
                   "--port", str(29750 + i)] + (["--enforce-eager"] if self.a.enforce_eager else [])
            if key in self.adapters:
                cmd += ["--adapter", str(self.adapters[key]["dir"])]
            log(f"captions {key} ({i + 1}/{len(self.models)}): GPU {self.a.gpu} "
                f"(log {(cap / f'{key}.log').relative_to(ROOT)})")
            t0, last = time.perf_counter(), time.perf_counter()
            with open(cap / f"{key}.log", "w", encoding="utf-8") as lf:
                p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
                try:
                    while p.poll() is None:
                        time.sleep(5)
                        if time.perf_counter() - last > 60:
                            last = time.perf_counter()
                            log(f"  captioning {key}: running ({time.perf_counter() - t0:.0f} s)")
                except KeyboardInterrupt:
                    p.terminate()
                    raise
            if p.returncode != 0:
                log(f"captions {key} FAILED (exit {p.returncode}); last lines of its log:\n{tail(cap / f'{key}.log')}")
                die(f"captioning failed for {key}; models finished before it are kept, rerun the same command to "
                    f"retry")
            log(f"captions {key}: done in {time.perf_counter() - t0:.0f} s")
        info = {}
        for key in self.models:
            rows = read_jsonl(cap / f"{key}.jsonl")
            if len(rows) != n:
                die(f"captions/{key}.jsonl has {len(rows)} of {n} clips")
            gi = json.load(open(cap / f"{key}.info.json"))
            info[key] = {"seconds": gi.get("seconds_generate"), "words_mean": round(statistics.fmean(r["words"] for r in rows), 1),
                         "hit_max_tokens": sum(r["finish_reason"] == "length" for r in rows)}
            log(f"captions {key}: {n} clips, {info[key]['words_mean']} words mean, "
                f"{info[key]['hit_max_tokens']} hit max_new_tokens")
        return {"models": info}

    # ---------------------------------------------------------------------------------------------- convert
    def convert(self) -> dict:
        conv = self.out / "conversion"
        conv.mkdir(exist_ok=True)
        env = dict(os.environ, OPENROUTER_API_KEY=load_api_key(), PYTHONIOENCODING="utf-8")
        n = self.a.clips
        status = {}
        extra = []
        prov = getattr(self.a, "converter_provider", "")
        if prov:
            # the frozen converter with ONLY its pinned provider replaced (same model, prompt, schema, post-processing):
            # a copy of config.toml in the results folder, run with --unfrozen; recorded in run_info / stages.json
            import tomllib
            src = (CONVERTER / "config.toml").read_text(encoding="utf-8")
            cur = tomllib.loads(src)["model"]["provider_only"]
            new = re.sub(r'(?m)^provider_only\s*=\s*\[[^\]]*\]', f'provider_only = ["{prov}"]', src, count=1)
            if tomllib.loads(new)["model"]["provider_only"] != [prov]:
                die("could not set the converter provider in the config copy")
            (conv / "config.toml").write_text(new, encoding="utf-8")
            extra = ["--config", str(conv / "config.toml"), "--unfrozen"]
            log(f"convert: provider {cur} -> [{prov}] (config copy conversion/config.toml; model, prompt, schema and "
                f"post-processing unchanged)")
        pending = list(self.models)
        for attempt in range(3):
            procs = []
            for key in pending:
                cmd = [sys.executable, "convert.py", "--input", str(self.out / "captions" / f"{key}.jsonl"),
                       "--db", str(conv / f"{key}.sqlite"), "--out", str(conv / f"{key}.claims.jsonl"),
                       "--max-cost", str(self.a.max_convert_cost), "--redo-changed", *extra]
                if attempt:
                    cmd.append("--retry-failed")
                lf = open(conv / f"{key}.log", "a", encoding="utf-8")
                procs.append((key, subprocess.Popen(cmd, cwd=CONVERTER, env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
            for key, p, lf in procs:
                p.wait()
                lf.close()
                status[key] = p.returncode
            pending = []
            for key in self.models:
                f = conv / f"{key}.claims.jsonl"
                rows = read_jsonl(f) if f.is_file() else []
                ok = [r for r in rows if r.get("status") in ("done", "skipped")]
                if len(ok) != n:
                    pending.append(key)
                    log(f"convert {key}: {len(ok)} of {n} converted (exit {status.get(key)}); log tail:\n"
                        f"{tail(conv / f'{key}.log', 15)}")
                    if status.get(key) in (3, 4):
                        die(f"converter stopped with exit {status[key]} (stop-class error: auth / credits / provider "
                            f"/ frozen-config mismatch); see {conv / f'{key}.log'}")
            if not pending:
                break
        if pending:
            die(f"conversion incomplete for {pending} after 3 passes; rerun the same command to continue")
        cost = {}
        for key in self.models:
            try:
                cost[key] = round(ro(conv / f"{key}.sqlite").execute(
                    "select coalesce(sum(cost_usd), 0) from calls").fetchone()[0], 5)
            except sqlite3.Error:
                cost[key] = None
        log(f"convert: all {n} clips of all {len(self.models)} models converted; cost {cost}")
        return {"cost_usd": cost, "converter_provider": getattr(self.a, "converter_provider", "") or "frozen (config.toml)"}

    # ----------------------------------------------------------------------------------------------- rubric
    def rubric(self, models: list[str] | None = None) -> dict:
        models = self.models if models is None else models
        preds = self.out / "preds"
        if preds.exists():
            shutil.rmtree(preds)
        preds.mkdir()
        for key in models:
            shutil.copyfile(self.out / "conversion" / f"{key}.claims.jsonl", preds / f"{key}.jsonl")
        truth = read_jsonl(self.out / "truth_input" / "clips.jsonl")
        write_jsonl([{"model": "teacher_gt", "clip_id": c["clip_id"], "description": c["teacher"]["description"],
                      "claims": c["teacher"]["runs"][0], "status": "ok"} for c in truth], preds / "teacher_gt.jsonl")
        rub = self.out / "rubric"
        if rub.exists():
            shutil.rmtree(rub)
        rub.mkdir()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", BENCH_DATA_ROOT=str(self.out / "truth_input"),
                   BENCH_OUT_ROOT=str(rub), BENCH_JUDGE_BACKEND=self.a.judge)
        if self.a.judge_model:
            env["BENCH_JUDGE_MODEL"] = self.a.judge_model
        logf = rub / "rubric.log"

        def call(*args) -> str:
            p = subprocess.run([sys.executable, "-m", *args], cwd=RUBRIC_CODE, env=env, capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
            with open(logf, "a", encoding="utf-8") as f:
                f.write(f"$ python -m {' '.join(args)}\n{p.stdout}{p.stderr}\n")
            if p.returncode != 0:
                die(f"python -m {' '.join(args)} failed:\n{(p.stdout + p.stderr)[-3000:]}")
            return p.stdout

        call("scripts.build_gt", "--timestamp", TRUTH_TIMESTAMP)
        s = call("scripts.score_all", "--preds", str(preds), "--out", str(rub / "results"))
        log("score_all:\n" + s.strip())
        for key in models + ["teacher_gt"]:
            call("scripts.export_facts", "--model", key, "--preds", str(preds))
        res = json.load(open(rub / "results" / "results_v3.json", encoding="utf-8"))

        def sc(m):
            r = res["models"].get(m, {})
            return r["policies"]["default"]["score"] if r.get("status") == "ok" else None
        ctl = {"empty_is_0": sc("control:empty") == 0, "generic_is_0": sc("control:generic") == 0,
               "golden_ge_6": (sc("control:golden") or 0) >= 6.0}
        if not all(ctl.values()):
            die(f"rubric controls failed: {ctl} (empty {sc('control:empty')}, generic {sc('control:generic')}, "
                f"golden {sc('control:golden')}): the run is invalid")
        log(f"rubric controls pass: empty {sc('control:empty'):.2f}, generic {sc('control:generic'):.2f}, "
            f"golden {sc('control:golden'):.2f}; teacher_gt {sc('teacher_gt'):.2f}")
        return {"scores": {m: sc(m) for m in models + ["teacher_gt", "control:golden"]}}

    # ---------------------------------------------------------------------------------------------- compare
    def compare(self) -> dict:
        res = json.load(open(self.out / "rubric" / "results" / "results_v3.json", encoding="utf-8"))
        models, b = self.models, self.ref
        adapters = [m for m in models if m != b]
        truth = {c["clip_id"]: c for c in read_jsonl(self.out / "truth_input" / "clips.jsonl")}
        caps = {k: {r["clip_id"]: r for r in read_jsonl(self.out / "captions" / f"{k}.jsonl")} for k in models}
        claims = {k: {r["clip_id"]: r for r in read_jsonl(self.out / "conversion" / f"{k}.claims.jsonl")}
                  for k in models}
        M = res["models"]
        for m in models:
            if M.get(m, {}).get("status") != "ok":
                die(f"rubric has no scores for {m}: {M.get(m)}")

        def pol(m, p="default"):
            return M[m]["policies"][p]

        def opt(m, p):
            return pol(m, p)["score"] if p in M[m]["policies"] else None

        rows_models = []
        for m in models + ["teacher_gt", "control:golden"]:
            if M.get(m, {}).get("status") != "ok":
                continue
            d = pol(m)
            rows_models.append({"model": m, "score": d["score"], "ci": d["ci"], "n": d["n_clips"],
                                "strict_variant": opt(m, "default_strict"), "truth_strict": opt(m, "strict"),
                                "truth_lenient": opt(m, "lenient")})
        clips = sorted(truth)
        S = {m: {c: pol(m)["clips"][c]["score"] * 10 for c in clips} for m in models}
        wil = res.get("comparisons", {}).get("wilcoxon_holm", {})
        eps = 1e-9

        def paired(x, y):                            # y - x, per clip, in points
            diffs = [S[y][c] - S[x][c] for c in clips]
            rng = random.Random(self.a.seed)
            boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(10000))
            wins, losses = sum(d > eps for d in diffs), sum(d < -eps for d in diffs)
            wkey = next((k for k in (f"{y} vs {x}", f"{x} vs {y}") if k in wil), None)
            by_lang = {}
            for c, d in zip(clips, diffs):
                by_lang.setdefault(truth[c].get("language"), []).append(d)
            return {"a": y, "b": x, "mean_delta": statistics.fmean(diffs), "ci95": [boots[249], boots[9749]],
                    "wins": wins, "ties": len(diffs) - wins - losses, "losses": losses,
                    "wilcoxon_holm": wil.get(wkey) if wkey else None,
                    "by_language": {k: {"n": len(v), "mean_delta": statistics.fmean(v)} for k, v in by_lang.items()}}

        pairs = [(b, a) for a in adapters] + [(adapters[i], adapters[j]) for i in range(len(adapters))
                                              for j in range(i + 1, len(adapters))]
        paired_rows = [paired(x, y) for x, y in pairs]

        per_type = []
        for t in pol(b)["per_type"]:
            row = {"type": t, "n_clips": pol(b)["per_type"][t].get("n_clips")}
            for m in models:
                row[m] = pol(m)["per_type"].get(t, {}).get("score")
            for a in adapters:
                row[f"delta_{a}"] = (row[a] - row[b]) if row[a] is not None and row[b] is not None else None
            per_type.append(row)

        lost = {}
        for m in models:
            acc = {}
            for r in read_jsonl(self.out / "rubric" / "results" / f"fact_results_{m}_default.jsonl"):
                if r.get("kind") == "fact":
                    acc[r["type"]] = acc.get(r["type"], 0.0) + r.get("loss_points", 0.0)
            lost[m] = {t: v / len(clips) for t, v in acc.items()}
        lost_rows = [{"type": t, **{m: lost[m].get(t, 0.0) for m in models}}
                     for t in sorted(set().union(*lost.values()), key=lambda t: -lost[b].get(t, 0.0))]

        def lenstats(k):
            w = [caps[k][c]["words"] for c in clips]
            return {"words_mean": round(statistics.fmean(w), 1), "words_median": statistics.median(w), "words_max": max(w),
                    "over_300_words": sum(x > 300 for x in w),
                    "hit_max_new_tokens": sum(caps[k][c]["finish_reason"] == "length" for c in clips),
                    "claims_mean": round(statistics.fmean(len(claims[k][c].get("claims") or []) for c in clips), 1)}
        length = {k: lenstats(k) for k in models}

        per_clip = []
        for c in clips:
            row = {"clip_id": c, "language": truth[c].get("language"), "duration_s": truth[c].get("duration")}
            row.update({f"score_{m}": round(S[m][c], 3) for m in models})
            row.update({f"delta_{a}": round(S[a][c] - S[b][c], 3) for a in adapters})
            row.update({f"words_{m}": caps[m][c]["words"] for m in models})
            row.update({f"claims_{m}": len(claims[m][c].get("claims") or []) for m in models})
            per_clip.append(row)
        with open(self.out / "per_clip.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_clip[0]))
            w.writeheader()
            w.writerows(per_clip)
        extremes = {}
        for a in adapters:
            srt = sorted(per_clip, key=lambda r: r[f"delta_{a}"])
            extremes[a] = {"largest_gains": srt[::-1][:5], "largest_losses": srt[:5]}

        st = res["stamps"]
        sample = {k: v for k, v in json.load(open(self.out / "sample.json")).items() if k != "clip_ids"}
        out = {"tag": self.tag, "baseline": b, "models": rows_models, "paired": paired_rows, "per_type": per_type,
               "points_lost_per_clip_by_type": lost_rows, "length": length, "extremes_vs_baseline": extremes,
               "stamps": st, "sample": sample,
               "adapters": {a: str(self.adapters[a]["dir"]) for a in adapters if a in self.adapters},
               "model_dirs": {k: str(d) for k, d in self.model_dirs.items()}}
        write_json(out, self.out / "comparison.json")

        f2 = lambda x: "n/e" if x is None else f"{x:.2f}"           # noqa: E731
        sgn = lambda x: "n/e" if x is None else f"{x:+.2f}"         # noqa: E731
        excl = sample.get("exclusion_source")
        excl_txt = "; ".join(f"{k}: {v}" for k, v in excl.items()) if isinstance(excl, dict) else str(excl)
        head = (f"# {' vs '.join(models)} (merged models; reference {b}), rubric v3.0.0: {self.tag}" if self.model_dirs
                else f"# Round 1 vs {' vs '.join(adapters)}, rubric v3.0.0: {self.tag}")
        L = [head, "",
             f"{len(clips)} clips no {'model' if self.model_dirs else 'adapter'} trained on (seed {self.a.seed}; {excl_txt}). Same clips, training "
             f"prompt, greedy, max_new_tokens {self.max_new_tokens}, one GPU, one model after another. Judge "
             f"`{st['judge_backend']}`, config `{st['config_hash']}`, converter prompt `{st.get('converter_prompt')}`. "
             f"Scores out of 10, 95% bootstrap CI over clips.", "",
             "| model | score | CI | strict variant | truth: strict | truth: lenient | clips |",
             "|---|---|---|---|---|---|---|"]
        for r in rows_models:
            L.append(f"| {r['model']} | {r['score']:.2f} | [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] | "
                     f"{f2(r['strict_variant'])} | {f2(r['truth_strict'])} | {f2(r['truth_lenient'])} | {r['n']} |")
        L += ["", "## Paired differences (per clip, points; A - B)", "",
              "| A - B | mean | 95% CI | wins / ties / losses | Wilcoxon-Holm p | significant | by language |",
              "|---|---|---|---|---|---|---|"]
        for p in paired_rows:
            wh = dict(p["wilcoxon_holm"] or {})
            if isinstance(wh.get("p_holm"), (int, float)):
                wh["p_holm"] = f"{wh['p_holm']:.3g}"
            lang = ", ".join(f"{k} {v['mean_delta']:+.2f} (n={v['n']})" for k, v in p["by_language"].items())
            L.append(f"| {p['a']} - {p['b']} | **{p['mean_delta']:+.2f}** | [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] | "
                     f"{p['wins']} / {p['ties']} / {p['losses']} | {wh.get('p_holm', 'n/a')} | "
                     f"{wh.get('significant', 'n/a')} | {lang} |")
        L += ["", "Bootstrap: 10,000 resamples of the clips. Wilcoxon-Holm: the rubric's own, Holm-corrected over all "
              "model pairs it compares.",
              "", "## Per-type scores (default policy, out of 10)", "",
              "| type | clips | " + " | ".join(models) + " | " + " | ".join(f"delta {a}" for a in adapters) + " |",
              "|" + "---|" * (2 + len(models) + len(adapters))]
        for r in per_type:
            L.append(f"| {r['type']} | {r['n_clips']} | " + " | ".join(f2(r[m]) for m in models) + " | "
                     + " | ".join(sgn(r[f'delta_{a}']) for a in adapters) + " |")
        L += ["", "## Points lost per clip, by type (from the fact rows; lower is better)", "",
              "| type | " + " | ".join(models) + " |", "|" + "---|" * (1 + len(models))]
        for r in lost_rows:
            L.append(f"| {r['type']} | " + " | ".join(f"{r[m]:.3f}" for m in models) + " |")
        L += ["", "## Length and claims", "",
              "| model | words mean | median | max | >300 words | hit max_new_tokens | claims per clip |",
              "|---|---|---|---|---|---|---|"]
        for k, v in length.items():
            L.append(f"| {k} | {v['words_mean']} | {v['words_median']} | {v['words_max']} | {v['over_300_words']} | "
                     f"{v['hit_max_new_tokens']} | {v['claims_mean']} |")
        for a in adapters:
            for title, rows in (("Largest gains", extremes[a]["largest_gains"]),
                                ("Largest losses", extremes[a]["largest_losses"])):
                L += ["", f"## {title}: {a} vs {b}", "", f"| clip | {b} | {a} | delta |", "|---|---|---|---|"]
                for r in rows:
                    L.append(f"| {r['clip_id']} | {r[f'score_{b}']:.2f} | {r[f'score_{a}']:.2f} | "
                             f"{r[f'delta_{a}']:+.2f} |")
        L += ["", "Files: `per_clip.csv`, `comparison.json`, `rubric/results/report_v3.md` (full rubric report), "
              "`rubric/results/fact_results_<model>_default.jsonl`, `captions/`, `conversion/`.", ""]
        (self.out / "comparison.md").write_text("\n".join(L), encoding="utf-8")
        n_head = 7 + len(rows_models) + 4 + len(paired_rows)
        log("\n" + "\n".join(L[:n_head]))
        return {"paired": {f"{p['a']} - {p['b']}": {"mean_delta": round(p["mean_delta"], 4),
                                                   "ci95": [round(x, 4) for x in p["ci95"]]} for p in paired_rows}}

    # ---------------------------------------------------------------------------------------------- package
    def package(self) -> dict:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            commit = None
        gen = {k: json.load(open(self.out / "captions" / f"{k}.info.json")) for k in self.models
               if (self.out / "captions" / f"{k}.info.json").is_file()}
        info = {"tag": self.tag, "args": {k: v for k, v in vars(self.a).items() if k != "func"}, "git_commit": commit,
                "adapters": {k: str(A["dir"]) for k, A in self.adapters.items()},
                "base": None if self.model_dirs else self.a.base,
                "model_dirs": {k: str(d) for k, d in self.model_dirs.items()}, "reference": self.ref,
                "max_new_tokens": self.max_new_tokens, "max_model_len": self.max_model_len,
                "preflight": json.load(open(self.out / "preflight.json")) if (self.out / "preflight.json").is_file() else None,
                "generation": gen, "stages": self.state,
                "ground_truth": json.load(open(GT_DIR / "info.json")) if (GT_DIR / "info.json").is_file() else None}
        write_json(info, self.out / "run_info.json")
        tar = RESULTS / f"{self.tag}.tar.gz"
        with tarfile.open(tar, "w:gz") as t:
            t.add(self.out, arcname=self.tag)
        log(f"results: {self.out.relative_to(ROOT)}/  ({tar.relative_to(ROOT)}, {tar.stat().st_size / 1e6:.1f} MB)")
        log(f"pull from your machine:  scp -P <port> root@<pod-ip>:{tar.as_posix()} .   "
            f"(or rsync -av the folder {self.out.as_posix()})")
        return {}


def cmd_run(a) -> int:
    r = Run(a)
    if r.model_dirs:
        log(f"=== evaluation {r.tag}: merged models " + ", ".join(f"{k} ({d})" for k, d in r.model_dirs.items())
            + f"; reference {r.ref}; GPU {a.gpu} ===")
    else:
        log(f"=== evaluation {r.tag}: {BASE_KEY} ({a.base}) vs "
            + ", ".join(f"{k} ({A['dir']})" for k, A in r.adapters.items()) + f"; GPU {a.gpu} ===")
    r.stage("preflight", r.preflight)
    r.stage("sample", r.sample)
    r.stage("prompts", r.prompts)
    r.stage("captions", r.captions, gpus=1)
    r.stage("convert", r.convert)
    r.stage("rubric", r.rubric)
    r.stage("compare", r.compare)
    r.package()
    r.mark("package", 0.0)
    log(f"done: {(r.out / 'comparison.md').relative_to(ROOT)}")
    return 0


def cmd_selftest(a) -> int:
    """CPU only, no API: sample + prompts + rubric with the teacher row and the controls (teacher ~8.9, golden >= 6)."""
    a.redo = list(STAGES)                       # always fresh
    r = Run(a, selftest=True)
    log(f"=== selftest {r.tag} (no GPU, no API) ===")
    r.stage("preflight", lambda: r.preflight(need_gpu=False, need_key=False))
    r.stage("sample", r.sample)
    try:
        r.stage("prompts", r.prompts)
    except Exception as e:                       # noqa: BLE001  (the prompt builder needs the training env)
        log(f"prompts: could not build here ({type(e).__name__}: {e}); skipped in the selftest")
    out = r.rubric(models=[])
    t = out["scores"]["teacher_gt"]
    ok = t is not None and t >= 8.0
    log(f"selftest {'PASS' if ok else 'FAIL'}: teacher_gt {t:.2f} (expected about 8.9), controls pass")
    return 0 if ok else 1


# --------------------------------------------------------------------------------------- GPU child (_gen)
def merge_adapter_into_vllm(llm, base_dir: Path, adapter_dir: Path) -> dict:
    """Merge the PEFT LoRA into vLLM's loaded weights: for every adapted module W' = W + (B @ A) * alpha / r in fp32,
    cast to bf16 (the formula of rime_grpo.train.moss_policy.iter_merged_weights, which the trainer pushed into
    vLLM every step), pushed with vLLM's own load_weights under the checkpoint name."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    ac = json.load(open(adapter_dir / "adapter_config.json"))
    r, alpha = ac["r"], ac["lora_alpha"]
    scaling = alpha / math.sqrt(r) if ac.get("use_rslora") else alpha / r
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    mods: dict[str, dict] = {}
    for k, t in sd.items():
        if not k.startswith("base_model.model."):
            raise RuntimeError(f"unexpected adapter key {k}")
        name = k[len("base_model.model."):]
        for part in ("A", "B"):
            tag = f".lora_{part}."
            if tag in name:
                mods.setdefault(name.split(tag)[0], {})[part] = t
                break
        else:
            raise RuntimeError(f"adapter key is neither lora_A nor lora_B: {k}")
    index = json.load(open(base_dir / "model.safetensors.index.json"))["weight_map"]
    vmodel = llm.llm_engine.model_executor.driver_worker.model_runner.model
    handles, loaded, missing = {}, 0, []
    for mod in sorted(mods):
        ab = mods[mod]
        if set(ab) != {"A", "B"}:
            raise RuntimeError(f"{mod}: incomplete LoRA pair {sorted(ab)}")
        wname = f"{mod}.weight"
        if wname not in index:
            raise RuntimeError(f"{wname} not in the base checkpoint")
        shard = index[wname]
        if shard not in handles:
            handles[shard] = safe_open(str(base_dir / shard), framework="pt", device="cpu")
        W = handles[shard].get_tensor(wname).to("cuda", torch.bfloat16)
        delta = (ab["B"].to("cuda", torch.float32) @ ab["A"].to("cuda", torch.float32)) * scaling
        Wn = (W.float() + delta).to(torch.bfloat16)
        got = vmodel.load_weights([(wname, Wn)])
        if got:
            loaded += 1
        else:
            missing.append(wname)
    llm.reset_prefix_cache()
    torch.cuda.empty_cache()
    return {"modules": len(mods), "loaded": loaded, "missing": missing[:20], "r": r, "alpha": alpha,
            "scaling": scaling}


def cmd_gen(a) -> None:
    out, key = Path(a.out), a.key
    cap = out / "captions"
    # the in-process vLLM engine wants a torch.distributed world of its own (as rime_grpo.train.loop sets it up)
    os.environ.update({"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                       "MASTER_PORT": str(a.port), "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    code = 1
    try:
        import soundfile as sf
        import torch
        import vllm
        from vllm import LLM, SamplingParams
        sys.path.insert(0, str(ROOT))
        from rime_grpo.train.loop import chatml

        t0 = time.perf_counter()
        prompts = read_jsonl(out / "prompts.jsonl")
        system = (out / "system_prompt.txt").read_text(encoding="utf-8")
        base = ROOT / a.base
        llm = LLM(model=str(base), gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len, max_num_seqs=64,
                  max_num_batched_tokens=8192, enable_prefix_caching=True,
                  distributed_executor_backend="external_launcher", enable_extensible_kv_cache=False,
                  limit_mm_per_prompt={"audio": 1}, seed=a.seed, trust_remote_code=True,
                  enforce_eager=a.enforce_eager)
        t_load = time.perf_counter() - t0
        print(f"[{key}] vLLM loaded in {t_load:.0f} s", flush=True)

        def audio(cid):
            y, sr = sf.read(str(AUDIO / f"{cid}.flac"), dtype="float32", always_2d=True)
            return y.mean(axis=1), sr

        def req(p):
            return {"prompt": chatml(system, p["user"]), "multi_modal_data": {"audio": audio(p["clip_id"])}}

        info = {"model": key, "base": str(base), "vllm": vllm.__version__, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0), "seconds_load": round(t_load, 1),
                "max_new_tokens": a.max_new_tokens, "max_model_len": a.max_model_len, "decoding": "greedy",
                "enforce_eager": a.enforce_eager}
        if a.adapter:
            probe = SamplingParams(temperature=0.0, max_tokens=32, logprobs=1, skip_special_tokens=True)
            before = llm.generate([req(prompts[0])], probe, use_tqdm=False)[0].outputs[0]
            t1 = time.perf_counter()
            m = merge_adapter_into_vllm(llm, base, Path(a.adapter))
            m["seconds"] = round(time.perf_counter() - t1, 1)
            print(f"[{key}] adapter merged: {m}", flush=True)
            if m["loaded"] != m["modules"] or m["missing"]:
                raise RuntimeError(f"adapter merge left modules unloaded: {m}")
            after = llm.generate([req(prompts[0])], probe, use_tqdm=False)[0].outputs[0]
            changed = (list(before.token_ids) != list(after.token_ids)
                       or abs((before.cumulative_logprob or 0.0) - (after.cumulative_logprob or 0.0)) > 1e-3)
            m["probe"] = {"tokens_same": list(before.token_ids) == list(after.token_ids),
                          "cum_logprob_before": before.cumulative_logprob, "cum_logprob_after": after.cumulative_logprob}
            print(f"[{key}] probe on {prompts[0]['clip_id']}: {m['probe']}", flush=True)
            if not changed:
                raise RuntimeError("the merged adapter did not change vLLM's output on the probe clip")
            info.update({"adapter": a.adapter, "adapter_sha256": sha256_file(Path(a.adapter) / "adapter_model.safetensors"),
                         "merge": m})
        t2 = time.perf_counter()
        sp = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, skip_special_tokens=True)
        outs = llm.generate([req(p) for p in prompts], sp, use_tqdm=False)
        info["seconds_generate"] = round(time.perf_counter() - t2, 1)
        rows = []
        for p, o in zip(prompts, outs):
            text = o.outputs[0].text.strip()
            rows.append({"clip_id": p["clip_id"], "model": key, "description": text, "words": count_words(text),
                         "tokens": len(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason,
                         "language": p["language"]})
        write_jsonl(rows, cap / f"{key}.jsonl")
        info["seconds_total"] = round(time.perf_counter() - t0, 1)
        write_json(info, cap / f"{key}.info.json")
        print(f"[{key}] {len(rows)} captions in {info['seconds_generate']} s", flush=True)
        code = 0
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        sys.stdout.flush()
    # leave without interpreter teardown (vLLM's allocator can print a CUDA error at exit), as the trainer does
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


# ------------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_gen":
        g = argparse.ArgumentParser()
        g.add_argument("--out", required=True)
        g.add_argument("--key", required=True)
        g.add_argument("--base", required=True)
        g.add_argument("--adapter", default="")
        g.add_argument("--gpu-mem", type=float, required=True)
        g.add_argument("--max-new-tokens", type=int, required=True)
        g.add_argument("--max-model-len", type=int, required=True)
        g.add_argument("--seed", type=int, required=True)
        g.add_argument("--port", type=int, required=True)
        g.add_argument("--enforce-eager", action="store_true")
        cmd_gen(g.parse_args(argv[1:]))
        return 0
    cmd = argv.pop(0) if argv and argv[0] in ("run", "selftest", "extract-truth") else "run"
    ap = argparse.ArgumentParser(prog="evaluation/evaluate.py " + cmd, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    if cmd != "extract-truth":
        ap.add_argument("--adapter", action="append", default=[], metavar="KEY=PATH",
                        help="adapter to evaluate against round 1 (repeatable; replaces the default list: "
                             + ", ".join(f"{k}={v.relative_to(ROOT).as_posix()}" for k, v in DEFAULT_ADAPTERS.items())
                             + ")")
        ap.add_argument("--model", action="append", default=[], metavar="KEY=MERGED_DIR",
                        help="merged captioner folder to evaluate as it is (repeatable; the first is the reference "
                             "of the paired comparison). With --model no --base / --adapter is used")
        ap.add_argument("--exclude-clips", default="", metavar="FILE",
                        help="clip ids never to evaluate on (text or jsonl; relative to the repo). Default with "
                             "--model: sample_10k.txt; default with --adapter: what the adapter folders say")
        ap.add_argument("--base", default="models/moss_round1", help="round-1 merged captioner, relative to the repo")
        ap.add_argument("--clips", type=int, default=64)
        ap.add_argument("--seed", type=int, default=2026)
        ap.add_argument("--tag", default="", help="results folder name (default <models>_n<N>_s<seed>)")
        ap.add_argument("--gpu", type=int, default=0, help="the one GPU; the models caption on it one after another")
        ap.add_argument("--gpu-mem", type=float, default=0.80, help="vLLM gpu_memory_utilization")
        ap.add_argument("--enforce-eager", action="store_true",
                        help="vLLM without CUDA graphs (less GPU memory); only for a GPU shared with other jobs. Off by "
                             "default, as in every reported evaluation")
        ap.add_argument("--max-new-tokens", type=int, default=0, help="default: the run's rollout.max_new_tokens")
        ap.add_argument("--max-model-len", type=int, default=0, help="default: the run's vllm.max_model_len")
        ap.add_argument("--judge", default="lexical", choices=["lexical", "hf"], help="rubric judge backend")
        ap.add_argument("--judge-model", default="", help="path of the HF judge (Qwen3-8B) for --judge hf")
        ap.add_argument("--max-convert-cost", type=float, default=1.0, help="USD ceiling per converter DB")
        ap.add_argument("--converter-provider", default="",
                        help="OpenRouter provider for the frozen converter instead of its pinned one (e.g. "
                             "siliconflow/fp8); only the provider changes")
        ap.add_argument("--redo", action="append", default=[], choices=STAGES,
                        help="rerun this stage and every later one (repeatable)")
        ap.add_argument("--no-verify-rubric", dest="verify_rubric", action="store_false",
                        help="skip verify_reproduce.py in the preflight")
    a = ap.parse_args(argv)
    if cmd == "extract-truth":
        return cmd_extract_truth(a)
    if cmd == "selftest":
        return cmd_selftest(a)
    return cmd_run(a)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:  # noqa: BLE001
        pass
    sys.exit(main())
