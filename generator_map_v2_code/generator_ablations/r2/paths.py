"""Every path of generator_ablations in one place.

generator_ablations = generator ablations of round 1, stage 1 (run 1-2 Dec; the package name r2 is historical): a no-training sampler sweep
(guidance interval, APG, CFG-Zero*, matched references), GROW-RL on the map model (test A1), references in training
(test B), Grow-FFN (test C), and one evaluation of everything (generator_methods' shared eval + 10-sample diversity).
Reused, never copied: generator_f5 (f5desc: model, sampler, mel cache, growffn), generator_f5_ctrl (f5ctrl: map
model, maps, consistency, trainer), generator_eval (scorer + its measurement code inside the reward worker),
generator_methods (runner, shared evaluation), generator_benchmark (adapters), generator_analysis (loss breakdown)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_ablations/
REPO = ROOT.parent
F5 = REPO / "generator_f5"
CTRL = REPO / "generator_f5_ctrl"
EVAL = REPO / "generator_eval"
BENCH = REPO / "generator_benchmark"
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"
DATA = ROOT / "data"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
F5_PY = BENCH / "envs" / "f5" / "bin" / "python"
MAIN_PY = REPO / "venv" / "bin" / "python"
MANIFEST = REPO / "data" / "train_25k" / "manifest.csv"


def setup_f5() -> None:
    """sys.path for the F5 env (f5desc, f5ctrl, the parser)."""
    for p in (F5, CTRL, REPO / "generator_parser3", ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def setup_eval() -> None:
    """sys.path for the main venv (the scorer's measurement code)."""
    for p in (EVAL, REPO / "generator_dsp", ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
