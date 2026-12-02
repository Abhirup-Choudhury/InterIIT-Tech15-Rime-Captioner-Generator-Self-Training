#!/usr/bin/env bash
# Generator evaluation on the FIXED 64 items (team rule: 64 per model), k = 10 samples per item.
#   repro/eval_generator.sh --generator g1=release/generator_g1_mapv2 --generator g2=release/generator_g2_combined \
#       --out reports/generator_eval_test64 [--split test64|select64] [--items ITEMS.jsonl] [--no-dsp] [--profile dev]
# A generator is a release bundle (or an ema.pt+meta.json checkpoint, or a loop ckpt/step_N folder): NAME=PATH or PATH.
# Steps per generator: render (fixed seeds, NFE 32) -> DSP post-stage -> generator_eval (LOCAL judge
# Qwen/Qwen2.5-Omni-7B @ ae9e1690, no API, profile dev) -> OUT/comparison.md. GPU: env GPU (default 0).
# --items must hold exactly 64 items (default: built from the 22k data with repro/gen/make_gen_items.py).
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
PY="$R/rime_grpo/.venv/bin/python"
REPO="$R"; source "$REPO/repro/lib/paths.sh"   # repro/paths.env: where the data and models were downloaded
SPLIT=test64; ITEMS=""; OUT=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --split) SPLIT="$2"; shift 2;;
    --items) ITEMS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --generator|--profile) ARGS+=("$1" "$2"); shift 2;;
    --no-dsp) ARGS+=("$1"); shift;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$OUT" ] || { echo "--out is required" >&2; exit 2; }
if ! printf '%s\n' "${ARGS[@]+"${ARGS[@]}"}" | grep -qx -- --generator; then   # none given: RIME_G1 / RIME_G2
  [ -n "${RIME_G1:-}" ] && ARGS+=(--generator "g1=$RIME_G1")
  [ -n "${RIME_G2:-}" ] && ARGS+=(--generator "g2=$RIME_G2")
fi
mkdir -p "$OUT"
if [ -z "$ITEMS" ]; then
  ITEMS="$OUT/items_$SPLIT.jsonl"
  "$PY" "$R/repro/gen/make_gen_items.py" --split "$SPLIT" --out "$ITEMS"
fi
N=$(grep -c . "$ITEMS")
[ "$N" -eq 64 ] || { echo "evaluation is fixed to 64 items; $ITEMS has $N" >&2; exit 2; }
exec "$PY" "$R/repro/gen/evaluate_generators.py" "${ARGS[@]}" --items "$ITEMS" --out "$OUT" --k 10 --gpu "${GPU:-0}"
