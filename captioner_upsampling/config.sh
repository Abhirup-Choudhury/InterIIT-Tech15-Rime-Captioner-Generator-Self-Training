# Settings for run.sh. Edit here, or override any value from the environment:
#   UPSAMPLE_FRACTION=0.10 bash run.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PY:-python}"                                        # Python 3.10+ with requirements.txt installed
DATA="${DATA:-$ROOT/data/dataset}"                        # dataset folder (DATA_FORMAT.md)
CAPTIONS="${CAPTIONS:-$ROOT/data/captions.jsonl}"         # the captioner's descriptions of the data points to rank
CAPTIONER_NAME="${CAPTIONER_NAME:-my_captioner}"          # must equal the "model" field in CAPTIONS
WORK="${WORK:-$ROOT/runs/run1}"                           # all outputs of this run

# ---- selection (select/select_config.py reads these)
export UPSAMPLE_FRACTION="${UPSAMPLE_FRACTION:-0.05}"     # lowest-scoring share of data points to upsample
export UPSAMPLE_FACTOR="${UPSAMPLE_FACTOR:-2}"            # copies of each upsampled data point (2 = doubled)
export UPSAMPLE_COUNT="${UPSAMPLE_COUNT:-0}"              # >0: upsample exactly this many instead of the fraction

# ---- rubric judge (open-text comparisons only; numbers / classes / times never go to the judge)
export BENCH_JUDGE_BACKEND="${BENCH_JUDGE_BACKEND:-lexical}"   # lexical (deterministic, no model) | hf (LLM judge)
export BENCH_JUDGE_MODEL="${BENCH_JUDGE_MODEL:-<path to a local Qwen3-8B folder>}"   # only for hf

# ---- steps to skip (1 = skip): useful when re-running only the selection with other settings
SKIP_CONVERT="${SKIP_CONVERT:-0}"
SKIP_SCORE="${SKIP_SCORE:-0}"

# API key (OpenRouter, for the converter): copy .env.example to .env and fill it in. Never printed.
if [ -f "$ROOT/.env" ]; then set -a; . "$ROOT/.env"; set +a; fi
export PYTHONIOENCODING=utf-8
mkdir -p "$WORK"
