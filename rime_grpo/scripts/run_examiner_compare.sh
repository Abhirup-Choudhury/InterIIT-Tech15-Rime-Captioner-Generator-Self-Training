#!/usr/bin/env bash
# Score the 256-clip partial-bank sample with every candidate examiner, one server at a time on GPU 1,
# then print the comparison against the 30B reference. Logs: logs/examiner_compare_<tag>.log
#
#   scripts/run_examiner_compare.sh            (expects runs/bench/rollouts_partial256/rollouts.jsonl)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=.venv/bin/python

stop_server() {
  pkill -f "[v]llm serve" || true
  for _ in $(seq 1 60); do pgrep -f "[v]llm serve" >/dev/null || break; sleep 2; done
  sleep 5
}

start_server() {   # $1 model dir, $2 log name, $3 extra vllm args
  stop_server
  local t0; t0=$(date +%s)
  MODEL="$1" GPUS=1 MAX_BATCH_TOKENS=32768 EXTRA_ARGS="${3:-}" nohup scripts/launch_examiner.sh > "logs/$2.log" 2>&1 &
  until curl -s 127.0.0.1:8001/v1/models | grep -q examiner; do
    if grep -qE "^(\(EngineCore[^)]*\) )?(ERROR|RuntimeError|ValueError)|Engine core initialization failed" "logs/$2.log"; then
      echo "server $1 failed to start, see logs/$2.log"; return 1
    fi
    sleep 3
  done
  echo "server $1 ready in $(( $(date +%s) - t0 )) s"
}

score() {   # $1 tag, rest: options
  local tag="$1"; shift
  $PY bench/examiner_compare.py score --tag "$tag" "$@" > "logs/examiner_compare_$tag.log" 2>&1
  echo "$tag: $(tail -1 "logs/examiner_compare_$tag.log" | cut -c1-200)"
}

TAGS=()
if curl -s 127.0.0.1:8001/v1/models | grep -q examiner && pgrep -f "[v]llm serve models/examiner-qwen3-30b" >/dev/null; then
  echo "30B already running"
else
  start_server models/examiner-qwen3-30b-a3b-fp8 examiner_qwen3_30b_cmp
fi
score qwen3_30b && TAGS+=(qwen3_30b)

if start_server models/examiner-qwen3-14b-fp8 examiner_qwen3_14b_cmp; then
  score qwen3_14b --no-think && TAGS+=(qwen3_14b)
  score qwen3_14b_hybrid --no-think --style hybrid && TAGS+=(qwen3_14b_hybrid)
fi
if start_server models/examiner-qwen3-14b-nvfp4 examiner_qwen3_14b_nvfp4_cmp; then
  score qwen3_14b_nvfp4 --no-think && TAGS+=(qwen3_14b_nvfp4)
fi
# Nemotron Nano 9B v2 dropped (2026-11-29, user decision): on the 16 dummy clips it agreed less with the 30B than
# Qwen3-14B and looped on JSON whitespace with the evidence prompt.
stop_server

$PY bench/examiner_compare.py compare --ref qwen3_30b "${TAGS[@]}"
