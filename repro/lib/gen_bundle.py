"""Generator release bundles (map-v2 family) and one loader for every generator checkpoint form.

Bundle folder (release/<name>/), self-describing and path independent:
    ema.pt            the full trained state: {"ctrl": map layers (inp, film), "desc_model": DiT + cross-attention + null}
    meta.json         the checkpoint's own meta.json, with "f5_ckpt" set to the relative marker "f5_base"
    f5_base/meta.json the description-model meta it was built on (generator_f5/checkpoints/f5_v1/full/s1500/meta.json:
                      architecture only; ema.pt overwrites every weight)
    duration.pt       DurNet (clip length when the description states none)
    SHA256SUMS        sha256 of every file above
    MODEL_CARD.json   what the model is and where it came from

Public models still read from the code tree at load time (never trained by us; see PUBLIC_DEPS):
SPRING_F5 checkpoint + vocab (architecture/vocab; its weights are overwritten by ema.pt), Vocos, the Flan-T5 text
encoder inside Indic Parler-TTS, and the Flan-T5 tokenizer.

    from repro.lib.gen_bundle import load
    g = load("release/generator_g1_mapv2", "cuda")            # -> infer.MapV2Generator
    wavs = g.generate(text, description, "hi", k=10, seed=0)

load() also accepts a plain checkpoint folder (ema.pt + meta.json, e.g. ctrl_v2/b/final or loop/runs/X/best/generator)
and a combined-loop checkpoint folder loop/runs/X/ckpt/step_N (merged on the fly by repro/gen/merge_gen_ckpt.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GEN = REPO / "generator_map_v2_code"
F5_BASE_META = GEN / "generator_f5" / "checkpoints" / "f5_v1" / "full" / "s1500"
DEFAULT_DUR = GEN / "generator_f5" / "checkpoints" / "f5_v1" / "duration.pt"
MARKER = "f5_base"

PUBLIC_DEPS = [   # (path in the code tree, HF repo, revision, what it is used for)
    ("generator_map_v2_code/generator_f5/models/SPRING_F5/checkpoints/{model_170000.pt,vocab.txt}",
     "SPRINGLab/SPRING_F5", "7c9a18e697184658a34b2e30be81cdac33349067",
     "F5-TTS architecture + character vocab (weights replaced by ema.pt)"),
    ("generator_map_v2_code/generator_f5/models/vocos-mel-24khz", "charactr/vocos-mel-24khz",
     "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21", "vocoder, mel -> 24 kHz"),
    ("generator_map_v2_code/generator_benchmark/models/indic-parler-tts", "ai4bharat/indic-parler-tts",
     "660bc53c64ae83150613264111708a0465211237", "frozen Flan-T5-large description encoder (text_encoder.* weights)"),
    ("generator_map_v2_code/generator_benchmark/models/flan-t5-tokenizer", "google/flan-t5-large",
     "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a", "description tokenizer"),
]


def setup_paths() -> None:
    """The generator's packages + the loop's extra wheels (loop/.deps) on sys.path (rime_grpo/.venv interpreter)."""
    for p in (GEN, GEN / "generator_f5", GEN / "generator_f5_ctrl", GEN / "generator_parser3"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    deps = REPO / "loop" / ".deps"
    if str(deps) not in sys.path:
        sys.path.append(str(deps))


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def kind(d: Path) -> str:
    d = Path(d)
    if (d / "meta.json").is_file() and (d / "ema.pt").is_file():
        meta = json.loads((d / "meta.json").read_text())
        return "bundle" if meta.get("f5_ckpt") == MARKER else "ckpt"
    if (d / "generator_train.pt").is_file():
        return "loop_step"
    raise ValueError(f"{d}: not a generator bundle, checkpoint (ema.pt + meta.json) or loop ckpt/step_N folder")


def verify(d: Path) -> dict:
    """SHA256SUMS of a bundle checked; returns {file: sha256}."""
    sums = {}
    for line in (Path(d) / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(None, 1)
        sums[name.strip().lstrip("*")] = h
    for name, h in sums.items():
        got = sha256(Path(d) / name)
        if got != h:
            raise ValueError(f"{d}/{name}: sha256 {got} != SHA256SUMS {h}")
    return sums


def resolve(d: Path, workdir: Path | None = None) -> tuple[Path, Path, dict]:
    """-> (a checkpoint folder load_trained can read, the duration.pt to use, info). Bundles become a temp folder
    with ema.pt symlinked and meta.json pointing at the bundle's f5_base (absolute); nothing in the bundle changes."""
    d = Path(d).resolve()
    k = kind(d)
    info = {"path": str(d), "kind": k}
    if k == "loop_step":
        sys.path.insert(0, str(REPO))
        from repro.gen.merge_gen_ckpt import merge
        out = Path(workdir or tempfile.mkdtemp(prefix="gen_merged_")) / d.name
        if not (out / "ema.pt").is_file():
            merge(d, out)
        info["merged_to"] = str(out)
        return out, DEFAULT_DUR, info
    if k == "ckpt":
        return d, (d / "duration.pt" if (d / "duration.pt").is_file() else DEFAULT_DUR), info
    if (d / "SHA256SUMS").is_file():
        info["sha256"] = verify(d)
    tmp = Path(workdir or tempfile.mkdtemp(prefix="gen_bundle_")) / d.name
    tmp.mkdir(parents=True, exist_ok=True)
    meta = json.loads((d / "meta.json").read_text())
    meta["f5_ckpt"] = str(d / MARKER)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    link = tmp / "ema.pt"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(d / "ema.pt", link)
    return tmp, d / "duration.pt", info


def load(d, device: str = "cuda", nfe: int = 32, workdir: Path | None = None):
    """-> (infer.MapV2Generator, info). Sampling = infer.py's shipped settings (NFE 32, CFG 2, map in the uncond
    branch, rescale 0.7) unless nfe is changed."""
    setup_paths()
    ckpt, dur, info = resolve(Path(d), workdir)
    from infer import MapV2Generator
    g = MapV2Generator(ckpt=str(ckpt), duration=str(dur), device=device, nfe=nfe)
    info.update({"nfe": nfe, "w": 2.0, "rescale": 0.7, "uncond_map": True})
    return g, info
