#!/usr/bin/env python3
"""Download / verify the public (not trained by us) models the generator and its scorer read, at pinned revisions,
into the paths the code expects. Files already present with the recorded sha256 are skipped.

    rime_grpo/.venv/bin/python repro/gen/fetch_public_models.py            # fetch what is missing, then verify
    rime_grpo/.venv/bin/python repro/gen/fetch_public_models.py --check    # verify only (exit 1 on any mismatch)
    rime_grpo/.venv/bin/python repro/gen/fetch_public_models.py --freeze   # (maintainers) record sha256 of the local files

indic-parler-tts is a gated repo: accept its licence on huggingface.co and export HF_TOKEN (or put it in
rime_grpo/.env). The sha256 of every file is in repro/gen/public_models.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GEN = "generator_map_v2_code"
MANIFEST = Path(__file__).with_name("public_models.json")
# name: (HF repo, revision, local folder (relative to the repo root), files (None = the whole repo), used for)
MODELS = {
    "spring_f5": ("SPRINGLab/SPRING_F5", "7c9a18e697184658a34b2e30be81cdac33349067",
                  f"{GEN}/generator_f5/models/SPRING_F5", None,
                  "generator: F5-TTS code (f5_tts) + architecture/vocab; weights replaced by our ema.pt"),
    "vocos": ("charactr/vocos-mel-24khz", "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21",
              f"{GEN}/generator_f5/models/vocos-mel-24khz", None, "generator: vocoder (mel -> 24 kHz)"),
    "indic_parler_tts": ("ai4bharat/indic-parler-tts", "660bc53c64ae83150613264111708a0465211237",
                         f"{GEN}/generator_benchmark/models/indic-parler-tts",
                         ["config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
                          "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json", "tokenizer.model"],
                         "generator: frozen Flan-T5-large description encoder (text_encoder.*); round-0 generator "
                         "(the whole model; its transformers 4.46.1 needs tokenizer.model); gated repo"),
    "flan_t5_tokenizer": ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a",
                          f"{GEN}/generator_benchmark/models/flan-t5-tokenizer",
                          ["config.json", "generation_config.json", "special_tokens_map.json", "spiece.model",
                           "tokenizer_config.json", "tokenizer.json"], "generator: description tokenizer"),
    "indicconformer": ("ai4bharat/indic-conformer-600m-multilingual", "2a77d305038dfc502fd9464e7d028b90381976cb",
                       f"{GEN}/generator_eval/models/indic-conformer-600m-multilingual", None,
                       "scorer: CER (IndicConformer, as the official intelligibility measure)"),
    "ecapa": ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
              f"{GEN}/generator_eval/models/spkrec-ecapa-voxceleb", None, "scorer: speaker diversity"),
    "qwen_omni_judge": ("Qwen/Qwen2.5-Omni-7B", "ae9e1690543ffd5c0221dc27f79834d0294cba00",
                        f"{GEN}/generator_eval/models/Qwen2.5-Omni-7B", None,
                        "scorer: the LOCAL audio-LLM judge of generator_eval (judge-routed and fixed checks); no API"),
    "mhubert": ("utter-project/mHuBERT-147", "7ad3fc0bc5106c58c9c13526abccad527150d135",
                f"{GEN}/generator_eval/models/mHuBERT-147",
                ["config.json", "preprocessor_config.json", "model.safetensors"],
                "scorer: naturalness features (diagnostic only)"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def local_files(d: Path) -> list[str]:
    return sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and ".cache" not in p.parts
                  and "__pycache__" not in p.parts and not p.name.endswith(".pyc"))


def load_env_token() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    env = REPO / "rime_grpo" / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")


DEST: Path | None = None    # --dest: download/verify in DEST/<name> instead of the code tree (then link_paths.py)


def where(name: str) -> Path:
    return DEST / name if DEST else REPO / MODELS[name][2]


def check(name: str, recorded: dict) -> list[str]:
    d = where(name)
    bad = []
    for rel, h in recorded.items():
        p = d / rel
        if not p.is_file() or sha256(p) != h:
            bad.append(rel)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--only", choices=list(MODELS), action="append")
    ap.add_argument("--dest", help="put the models in DEST/<name>/ (any path; set RIME_PUBLIC_MODELS=DEST so "
                                   "repro/link_paths.py links them into the code tree)")
    a = ap.parse_args()
    global DEST
    DEST = Path(a.dest).expanduser().resolve() if a.dest else None
    names = a.only or list(MODELS)
    man = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else {}
    if a.freeze:
        for n in names:
            repo, rev, local, files, use = MODELS[n]
            d = REPO / local
            rels = files if files else local_files(d)
            man[n] = {"repo": repo, "revision": rev, "local_dir": local, "used_for": use,
                      "files": {r: sha256(d / r) for r in rels}}
            print(f"{n}: {len(rels)} files recorded")
        MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
        return 0
    load_env_token()
    failed = 0
    for n in names:
        repo, rev, local, files, use = MODELS[n]
        rec = (man.get(n) or {}).get("files")
        if not rec:
            print(f"{n}: no sha256 recorded in {MANIFEST.name}", file=sys.stderr)
            failed += 1
            continue
        bad = check(n, rec)
        if bad and not a.check:
            from huggingface_hub import hf_hub_download
            for rel in bad:
                hf_hub_download(repo, rel, revision=rev, local_dir=str(where(n)))
            bad = check(n, rec)
        print(f"{'OK  ' if not bad else 'FAIL'} {n:18s} {repo}@{rev[:12]}  {len(rec)} files"
              + (f"  mismatched/missing: {bad[:5]}" if bad else ""))
        failed += bool(bad)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
