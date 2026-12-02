#!/usr/bin/env bash
# Targeted resampling of the next round's training pool (Stage 3 of a round): score every pool clip with the current
# captioner AND the current generator, then per model upsample its weakest 5% (x2) and remove its easiest 5%.
#
#   repro/upsample/run_upsample.sh --captioner DIR --generator DIR --out runs/upsample/NAME \
#       [--pool loop/data/train.txt] [--n 100] [--seed 2026] [--up 0.05] [--drop 0.05] [--factor 2] [--gpu 0]
#
#   1 pick      repro/upsample/pick_pool.py: N clips of the pool (0 = all) + the exclusion list that pins the
#               evaluator to exactly them
#   2 captioner rime_grpo/evaluation/evaluate.py with --model cap=DIR (merged captioner): greedy captions, frozen
#               converter (deepseek-v4-flash-0731 v7, ~$0.0005 per clip), rubric v3 -> per-clip fact_results
#   3 rank      captioner_upsampling/select/select_upsample.py (the team's selection step, unchanged): per-clip
#               captioner score = 10 x the rubric's unclipped raw score -> scores_sorted.csv
#   4 generator repro/gen pipeline on the same clips (reference description + transcript -> k samples + DSP stage),
#               scored without the LLM judge (profile nojudge: DSP relevance + CER) -> generator_scores.csv
#   5 select    repro/upsample/select_joint.py -> next_round_manifest.csv (source + labeler of every clip),
#               next_round_expanded.txt, selection_info.json
# --generator none skips 4 (captioner-only selection).
#
# Reuse finished evaluations instead (no inference at all; what the 64-clip test does):
#   repro/upsample/run_upsample.sh --from-eval rime_grpo/evaluation/results/c1_vs_c2_n64_s2026 --captioner-key c2 \
#       --generator-scores reports/generator_eval_cap64/g2_per_item.csv --out runs/upsample/eval64
#   = steps 3 and 5 only, on the clips of that captioner evaluation (its clips.txt is the pool).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO/rime_grpo/.venv/bin/python"
source "$REPO/repro/lib/paths.sh"   # repro/paths.env: where the data and models were downloaded
POOL="$REPO/loop/data/train.txt"; N=100; SEED=2026; UP=0.05; DROP=0.05; FACTOR=2; GPU=0; CAP=""; GEN=""; OUT=""
FROM_EVAL=""; CAPKEY=""; GEN_CSV=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --captioner) CAP="$(realpath "$2")"; shift 2 ;; --generator) GEN="$2"; shift 2 ;;
    --out) OUT="$(realpath -m "$2")"; shift 2 ;; --pool) POOL="$(realpath "$2")"; shift 2 ;;
    --n) N="$2"; shift 2 ;; --seed) SEED="$2"; shift 2 ;; --up) UP="$2"; shift 2 ;; --drop) DROP="$2"; shift 2 ;;
    --factor) FACTOR="$2"; shift 2 ;; --gpu) GPU="$2"; shift 2 ;;
    --from-eval) FROM_EVAL="$(realpath "$2")"; shift 2 ;; --captioner-key) CAPKEY="$2"; shift 2 ;;
    --generator-scores) GEN_CSV="$(realpath "$2")"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
if [[ -n "$FROM_EVAL" ]]; then
  [[ -n "$CAPKEY" && -n "$OUT" ]] || { sed -n 2,25p "$0"; exit 2; }
  mkdir -p "$OUT"; R="$FROM_EVAL"
  cp "$R/clips.txt" "$OUT/pool.txt"
  echo "== reuse $R (captioner key $CAPKEY, $(wc -l < "$OUT/pool.txt") clips): no captioning, no rendering"
  echo "== 3/5 rank the captioner's scores (captioner_upsampling/select/select_upsample.py)"
  UPSAMPLE_FRACTION="$UP" UPSAMPLE_FACTOR="$FACTOR" "$PY" "$REPO/captioner_upsampling/select/select_upsample.py" \
    --facts "$R/rubric/results/fact_results_${CAPKEY}_default.jsonl" --captions "$R/captions/$CAPKEY.jsonl" \
    --clips "$R/truth_input/clips.jsonl" --out "$OUT/captioner_rank"
  GEN_ARGS=()
  [[ -n "$GEN_CSV" ]] && GEN_ARGS=(--generator-scores "$GEN_CSV" --generator-name "$(basename "$(dirname "$GEN_CSV")")")
  echo "== 5/5 select"
  "$PY" "$REPO/repro/upsample/select_joint.py" --pool "$OUT/pool.txt" \
    --captioner-scores "$OUT/captioner_rank/scores_sorted.csv" --captioner-name "$CAPKEY" \
    "${GEN_ARGS[@]}" --out "$OUT/selection" --up "$UP" --drop "$DROP" --factor "$FACTOR"
  echo "done: $OUT/selection/next_round_manifest.csv"; exit 0
fi
[[ -z "$CAP" && -n "${RIME_C2:-}" ]] && CAP="$(realpath "$RIME_C2")"       # defaults: the paths file
[[ -z "$GEN" && -n "${RIME_G2:-}" ]] && GEN="$RIME_G2"
[[ -n "$CAP" && -n "$OUT" && -n "$GEN" ]] || { sed -n 2,25p "$0"; exit 2; }
mkdir -p "$OUT"
TAG="upsample_$(basename "$OUT")"

echo "== 1/5 pick the pool clips"
"$PY" "$REPO/repro/upsample/pick_pool.py" --out "$OUT" --pool "$POOL" --n "$N" --seed "$SEED"
NPICK=$(wc -l < "$OUT/pool.txt")

echo "== 2/5 captioner: captions + converter + rubric on the $NPICK pool clips"
"$PY" "$REPO/repro/verify_models.py" --quick "$CAP"
(cd "$REPO/rime_grpo" && "$PY" evaluation/evaluate.py run --model "cap=$CAP" --clips "$NPICK" --seed "$SEED" \
   --exclude-clips "$OUT/exclude.txt" --tag "$TAG" --gpu "$GPU" --max-new-tokens 1024 --max-model-len 6144 \
   --no-verify-rubric --converter-provider "${CONVERTER_PROVIDER-siliconflow/fp8}" --max-convert-cost "$("$PY" -c "print(max(1.0, $NPICK * 0.002))")")
R="$REPO/rime_grpo/evaluation/results/$TAG"
cmp -s <(sort "$OUT/pool.txt") <(sort "$R/clips.txt") || { echo "the evaluator scored other clips than the pool" >&2; exit 1; }

echo "== 3/5 rank the captioner's scores (captioner_upsampling/select/select_upsample.py)"
UPSAMPLE_FRACTION="$UP" UPSAMPLE_FACTOR="$FACTOR" "$PY" "$REPO/captioner_upsampling/select/select_upsample.py" \
  --facts "$R/rubric/results/fact_results_cap_default.jsonl" --captions "$R/captions/cap.jsonl" \
  --clips "$R/truth_input/clips.jsonl" --out "$OUT/captioner_rank"

GEN_ARGS=()
if [[ "$GEN" != "none" ]]; then
  echo "== 4/5 generator: render the reference descriptions of the pool clips, DSP stage, score (no LLM judge)"
  GPU="$GPU" bash "$REPO/repro/gen/score_clips.sh" --generator "$(realpath "$GEN")" --clips "$OUT/pool.txt" \
    --out "$OUT/generator" --csv "$OUT/generator_scores.csv"
  GEN_ARGS=(--generator-scores "$OUT/generator_scores.csv" --generator-name "$(basename "$GEN")")
fi

echo "== 5/5 select"
"$PY" "$REPO/repro/upsample/select_joint.py" --pool "$OUT/pool.txt" \
  --captioner-scores "$OUT/captioner_rank/scores_sorted.csv" --captioner-name "$(basename "$CAP")" \
  "${GEN_ARGS[@]}" --out "$OUT/selection" --up "$UP" --drop "$DROP" --factor "$FACTOR"
echo "done: $OUT/selection/next_round_manifest.csv"
