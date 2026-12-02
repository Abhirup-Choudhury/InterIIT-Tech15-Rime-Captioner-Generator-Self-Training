"""All locations in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # generator_benchmark/
REPO = ROOT.parent
MODELS = ROOT / "models"                            # fetch_models.py puts the checkpoints here
ENVS = ROOT / "envs"                                # per-model python environments (setup_envs.py)
RUNS = ROOT / "runs"                                # generated audio and results
DATA = REPO / "data"
EVAL_DIR = REPO / "generator_eval"
MAIN_PYTHON = REPO / "venv" / "bin" / "python"      # the python that runs generator_eval (and models without their own env)
LOCK = MODELS / "models.lock.json"
