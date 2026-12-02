"""Every path in one place. generator_eval (claims schema, converter prompt + validator, checks, scorer), generator_dsp
(the renderer), generator_benchmark (items, eval environment) and generator_fine_tune (compare helpers) are put on
sys.path so their code is reused, never copied."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_claims/
REPO = ROOT.parent
EVAL = REPO / "generator_eval"
DSP = REPO / "generator_dsp"
BENCH = REPO / "generator_benchmark"
FT = REPO / "generator_fine_tune"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
MODELS = ROOT / "models"
MAIN_PY = REPO / "venv" / "bin" / "python"
BASE_V2 = BENCH / "runs" / "ft_eval500_base_v2" / "indic-parler-tts"          # the raw samples Stage A rendered
STAGE_A = DSP / "runs" / "stage_a"                                            # Stage A (gold claims) renders + scores

for p in (EVAL, DSP, FT, BENCH):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def eval_env_defaults() -> None:
    """The benchmark's own eval environment (database, local judge, offline hub) before generator_eval reads its
    settings; only GENEVAL_* / HF_HUB_OFFLINE, never overriding what the caller set."""
    from bench.evaluate import eval_env
    for k, v in eval_env().items():
        if k.startswith(("GENEVAL_", "HF_HUB_OFFLINE")):
            os.environ.setdefault(k, v)
