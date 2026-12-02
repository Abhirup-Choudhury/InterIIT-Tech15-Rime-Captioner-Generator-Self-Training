"""Every path of generator_f5_ctrl in one place.

generator_f5_ctrl = two ways to get the description's pauses and pitch into F5's own audio instead of DSP's cuts:
  part 1 (no training)  SDEdit: a DSP-edited clip (timeline + pitch groups) partly noised and redrawn by generator_f5's
                        trained model, then the DSP recording groups; plus references matched to the described pitch
  part 2 (Phase 2)      the control map (maps.py) + a consistency loss (ControlNet++): F5 trained to follow the
                        description's pauses and pitch drawn on the time axis
Reused, never copied: generator_f5 (model, sampler, mel cache, checkpoints), generator_parser3 (the parser),
generator_dsp / generator_claims / generator_raft_dsp (DSP renders), generator_benchmark (adapters), generator_methods
(shared evaluation, runner), generator_eval (the scorer)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_f5_ctrl/
REPO = ROOT.parent
F5 = REPO / "generator_f5"
P3 = REPO / "generator_parser3"
BENCH = REPO / "generator_benchmark"
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"
DATA = ROOT / "data"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
RAFT_A_MERGED = REPO / "generator_raft" / "checkpoints" / "raft_full" / "A" / "merged"   # the submission's generator


def setup() -> None:
    for p in (F5, P3, BENCH, ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def data_dir(cfg: dict) -> Path:
    return DATA / cfg["name"]
