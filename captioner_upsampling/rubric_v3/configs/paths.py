"""All file locations. Override the data/output roots with environment variables
(BENCH_DATA_ROOT, BENCH_OUT_ROOT) so the same code runs on any machine."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

ATOMS_FILE = Path(os.environ.get("BENCH_ATOMS_FILE", REPO_ROOT / "schema" / "atoms_v3.json"))

# evaluation data (canonical clip format, see data/sources.py)
DATA_ROOT = Path(os.environ.get("BENCH_DATA_ROOT", REPO_ROOT / "examples" / "demo_evaldata"))
CLIPS_FILE = DATA_ROOT / "clips.jsonl"
WAV_DIR = DATA_ROOT / "wavs"

OUT_ROOT = Path(os.environ.get("BENCH_OUT_ROOT", REPO_ROOT / "artifacts"))
RUBRIC_FILE = OUT_ROOT / "rubrics_v3.jsonl"            # truth facts per clip (generated)
OVERLAY_FILE = OUT_ROOT / "truth_overrides.jsonl"       # resolved-truth overlay (generated)
PLANTED_FILE = OUT_ROOT / "planted_v3.jsonl"            # planted false items (generated)
CACHE_DIR = OUT_ROOT / "cache"                          # converter / judge / router caches
CLAIMS_DIR = OUT_ROOT / "claims"                        # converted candidate claims per model
RESULTS_DIR = OUT_ROOT / "results"
CALIBRATION_FILE = OUT_ROOT / "verifier_calibration.json"

PREDS_DIR = Path(os.environ.get("BENCH_PREDS_DIR", REPO_ROOT / "examples" / "demo_preds"))

# optional external converter package (not needed in this pipeline: claims are pre-converted). Put it next to scoring/.
CONVERTER_API_DIR = REPO_ROOT / "converter_api"
