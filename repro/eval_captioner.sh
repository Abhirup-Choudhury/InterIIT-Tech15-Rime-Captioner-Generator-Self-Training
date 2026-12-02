#!/usr/bin/env bash
# Captioner evaluation on MERGED model folders: rubric v3 score /10 on 64 held-out clips (fixed: --clips 64,
# --seed 2026), paired comparison against the first model. Wraps rime_grpo/evaluation/evaluate.py (the team's
# evaluator) + rubric_scorer (frozen converter deepseek-v4-flash-0731 v7 + rubric_v3, lexical judge).
#
#   repro/eval_captioner.sh --model c2=/path/captioner_c2_combined          (the distributed captioner alone)
#   repro/eval_captioner.sh --model c1=/path/captioner_c1_sft_grpo --model c2=/path/captioner_c2_combined \
#   (no --model: RIME_C1 and RIME_C2 from repro/paths.env)
#       [--tag NAME] [--gpu 0] [--judge hf --judge-model /path/Qwen3-8B] [--exclude-clips FILE]
#
# Held-out clips: drawn (seed 2026) from the 22k ground truth minus --exclude-clips (default
# rime_grpo/sample_10k.txt, which holds every clip any released model trained on).
# Converter provider: CONVERTER_PROVIDER (default siliconflow/fp8; empty = the frozen baidu/fp8 pin).
# Needs: OPENROUTER_API_KEY (env or rime_grpo/.env), the 22k data in place (repro/check_data.py), one 48 GB GPU.
# Output: rime_grpo/evaluation/results/<tag>/ (comparison.md, per_clip.csv, captions/, rubric/) + <tag>.tar.gz.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO/rime_grpo/.venv/bin/python"
source "$REPO/repro/lib/paths.sh"   # repro/paths.env: where the data and models were downloaded
models=(); rest=(); dirs=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) d="$(realpath "${2#*=}")"; models+=(--model "${2%%=*}=$d"); dirs+=("$d"); shift 2 ;;
    --clips|--seed) echo "evaluation is fixed to 64 clips, seed 2026" >&2; exit 2 ;;
    *) rest+=("$1"); shift ;;
  esac
done
if [[ ${#models[@]} -eq 0 ]]; then        # no --model: the paths file's RIME_C1 / RIME_C2
  for kv in "c1=${RIME_C1:-}" "c2=${RIME_C2:-}"; do
    [[ -n "${kv#*=}" ]] && { d="$(realpath "${kv#*=}")"; models+=(--model "${kv%%=*}=$d"); dirs+=("$d"); }
  done
fi
[[ ${#models[@]} -ge 2 ]] || { echo "give --model KEY=DIR (merged folder), or RIME_C1/RIME_C2 in repro/paths.env" >&2; exit 2; }
cd "$REPO/rime_grpo"
# 1. the released folders are what their SHA256SUMS say (prints the lineage from MODEL_CARD.json)
"$PY" "$REPO/repro/verify_models.py" "${dirs[@]}"
# 2. ground truth (once) + rubric self-check tolerant to line endings / last-digit float differences
[[ -f evaluation/ground_truth/clips_22k.jsonl.gz ]] || "$PY" evaluation/evaluate.py extract-truth
"$PY" "$REPO/repro/check_rubric.py"
# 3. the evaluation (each stage resumes if rerun with the same --tag)
# converter provider: the frozen converter is pinned to baidu/fp8, which rate-limited (HTTP 429) on 2026-12-02;
# siliconflow/fp8 serves the same model. Only the provider changes. CONVERTER_PROVIDER= (empty) = the frozen pin.
exec "$PY" evaluation/evaluate.py run "${models[@]}" --clips 64 --seed 2026 --max-new-tokens 1024 \
  --max-model-len 6144 --no-verify-rubric --converter-provider "${CONVERTER_PROVIDER-siliconflow/fp8}" "${rest[@]}"
