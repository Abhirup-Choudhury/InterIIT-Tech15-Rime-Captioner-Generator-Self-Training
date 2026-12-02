"""Every path in one place. generator_eval/ (scorer: claims, checks, describe_clip) and generator_fine_tune/ (compare
helpers) are put on sys.path so their code is reused, never copied: the renderer measures and checks exactly as the
scorer does."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_dsp/
REPO = ROOT.parent
EVAL = REPO / "generator_eval"
BENCH = REPO / "generator_benchmark"
FT = REPO / "generator_fine_tune"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
MAIN_PY = REPO / "venv" / "bin" / "python"

for p in (EVAL, FT, BENCH):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# the benchmark's own eval environment (database, local judge, offline hub), before generator_eval reads its settings
import os                                                                    # noqa: E402
from bench.evaluate import eval_env                                          # noqa: E402

for k, v in eval_env().items():
    if k.startswith(("GENEVAL_", "HF_HUB_OFFLINE")):
        os.environ.setdefault(k, v)
