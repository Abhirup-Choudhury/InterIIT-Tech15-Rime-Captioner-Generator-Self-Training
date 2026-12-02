"""Every path in one place. This folder holds the orchestration, configs, DSP renders, logs and reports; the data and
checkpoints of each run are written by the reused modules where they keep them: generator_raft/data/<name> and
generator_raft/checkpoints/<name> (raft.score / select / train / merge), generator_dpo/data/<name>_pairs and
generator_dpo/checkpoints/<name>_dpo (dpo.reference / train / merge). Nothing is copied from those folders' code."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_raft_dsp/
REPO = ROOT.parent
RAFT = REPO / "generator_raft"
DPO = REPO / "generator_dpo"
CLAIMS = REPO / "generator_claims"
BENCH = REPO / "generator_benchmark"
EVAL = REPO / "generator_eval"
RUNS = ROOT / "runs"                                  # DSP renders + their scores: runs/<name>/<what>/<clip>/<k>.wav
CLAIMS_CACHE = ROOT / "claims"                        # claims_<converter>.jsonl, shared by every run
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
MAIN_PY = REPO / "venv" / "bin" / "python"
PY = BENCH / "envs" / "parler" / "bin" / "python"    # the Parler environment (training, merging)
RAFT_DATA = RAFT / "data"
RAFT_CKPT = RAFT / "checkpoints"
DPO_DATA = DPO / "data"
DPO_CKPT = DPO / "checkpoints"

for _p in (CLAIMS, RAFT, DPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from conv import paths as _conv_paths                 # noqa: E402,F401  (generator_eval / dsp / bench / ft on sys.path)
