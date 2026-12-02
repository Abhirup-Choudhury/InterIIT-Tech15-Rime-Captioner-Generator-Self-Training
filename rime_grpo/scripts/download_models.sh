#!/usr/bin/env bash
# Download the frozen examiner and the MOSS base model into models/.
# Resumable (hf download skips finished files). Logs wall time per model to runs/bench/download_timings.jsonl.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p models runs/bench

NEED_GB=60
FREE_GB=$(df --output=avail -BG . | tail -1 | tr -dc '0-9')
if [ "$FREE_GB" -lt "$NEED_GB" ]; then
  echo "Only ${FREE_GB}GB free, need ${NEED_GB}GB. Aborting." >&2
  exit 1
fi

fetch() {  # repo_id local_dir
  local repo="$1" dir="$2" t0 t1
  t0=$(date +%s)
  hf download "$repo" --local-dir "$dir"
  t1=$(date +%s)
  printf '{"script":"download_models","stage":"%s","out":"%s","gpus":0,"seconds":%d,"gb":"%s","end":"%s"}\n' \
    "$repo" "$dir" "$((t1 - t0))" "$(du -sBG "$dir" | cut -f1)" "$(date '+%F %T')" >> runs/bench/download_timings.jsonl
}

fetch Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 models/examiner-qwen3-30b-a3b-fp8
fetch OpenMOSS-Team/MOSS-Audio-8B-Instruct models/moss-audio-8b-instruct
echo "done"; du -sh models/*; df -h . | tail -1
