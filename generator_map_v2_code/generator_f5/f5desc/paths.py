"""Every path of generator_f5 in one place.

generator_f5 = a new generator next to Parler: SPRING_F5 (F5-TTS v1 Base, flow matching on 24 kHz mel, Vocos vocoder)
+ Parler's own Flan-T5-large description encoder through new cross-attention + a duration predictor. Parler itself is
not changed. Reused code (never copied): SPRING_F5's f5_tts package (models/SPRING_F5), generator_methods (the shared
evaluation and report), generator_benchmark (generation), generator_eval (the scorer)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_f5/
REPO = ROOT.parent
MODELS = ROOT / "models"
SPRING = MODELS / "SPRING_F5"                          # SPRINGLab/SPRING_F5 (Apache-2.0): f5_tts code + checkpoint
SPRING_CKPT = SPRING / "checkpoints" / "model_170000.pt"
SPRING_VOCAB = SPRING / "checkpoints" / "vocab.txt"
INDICF5 = MODELS / "IndicF5"                           # ai4bharat/IndicF5: gated; used only if someone downloads it
VOCOS = MODELS / "vocos-mel-24khz"                     # charactr/vocos-mel-24khz (MIT)
BENCH = REPO / "generator_benchmark"
PARLER = BENCH / "models" / "indic-parler-tts"         # its text_encoder.* weights = the description encoder we reuse
T5_TOK = BENCH / "models" / "flan-t5-tokenizer"        # the description tokenizer Parler's adapter uses
DATA = REPO / "data"
TRAIN = DATA / "train_25k"                             # 25k clips (12.5k hi + 12.5k ta), 24 kHz FLAC, gold descriptions
F5_PY = BENCH / "envs" / "f5" / "bin" / "python"       # generator_benchmark/setup_envs.py f5
MAIN_PY = REPO / "venv" / "bin" / "python"
CACHE = ROOT / "data"                                  # mel / text caches, the reference pool
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"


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
