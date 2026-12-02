#!/usr/bin/env bash
# Start the frozen examiner (Qwen3-30B-A3B-Instruct FP8) as a vLLM OpenAI-compatible server.
#
#   scripts/launch_examiner.sh                 # TP=1 on GPU 1, port 8001
#   GPUS=0,1 TP=2 UTIL=0.42 scripts/launch_examiner.sh
#
# Env: GPUS (CUDA ids), TP (tensor-parallel size), UTIL (gpu memory fraction), PORT, MAX_LEN, MAX_SEQS,
#      MAX_BATCH_TOKENS, EXTRA_ARGS (extra vllm serve flags), MODEL.
# Sleep mode is on: POST /sleep?level=1 frees the GPU memory, POST /wake_up restores it (needs dev mode).
# The server binds to 127.0.0.1 only. Usage reports how many prompt tokens came from the prefix cache.
# JSON whitespace is left to the model: forcing whitespace-free JSON (structured-outputs disable_any_whitespace)
# made the examiner return null for 5 of 63 anchors it otherwise extracts correctly (runs/bench/calibration_*).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

GPUS="${GPUS:-1}"
TP="${TP:-1}"
UTIL="${UTIL:-0.90}"
PORT="${PORT:-8001}"
MAX_LEN="${MAX_LEN:-8192}"
MAX_SEQS="${MAX_SEQS:-256}"
MAX_BATCH_TOKENS="${MAX_BATCH_TOKENS:-}"   # tokens per scheduling step; empty = vLLM default
MODEL="${MODEL:-models/examiner-qwen3-30b-a3b-fp8}"

# Keep the server's CPU threads on the NUMA node of its GPU (GPU0 -> node 0, GPU1 -> node 1). Skipped for TP>1.
PIN=()
if [ "$TP" = "1" ]; then
  case "$GPUS" in
    0) CPUS="0-31,64-95"; NODE=0 ;;
    1) CPUS="32-63,96-127"; NODE=1 ;;
    *) CPUS=""; NODE="" ;;
  esac
  if [ -n "$CPUS" ]; then
    if command -v numactl >/dev/null 2>&1; then PIN=(numactl --cpunodebind="$NODE" --membind="$NODE")
    else PIN=(taskset -c "$CPUS"); fi
  fi
fi

EXTRA=()
[ -n "$MAX_BATCH_TOKENS" ] && EXTRA+=(--max-num-batched-tokens "$MAX_BATCH_TOKENS")
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && EXTRA+=($EXTRA_ARGS)     # extra vllm serve flags, e.g. EXTRA_ARGS="--enforce-eager"

export CUDA_VISIBLE_DEVICES="$GPUS"
export VLLM_SERVER_DEV_MODE=1          # exposes /sleep, /wake_up, /is_sleeping
exec "${PIN[@]}" .venv/bin/vllm serve "$MODEL" \
  --served-model-name examiner \
  --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-sleep-mode "${EXTRA[@]}"
