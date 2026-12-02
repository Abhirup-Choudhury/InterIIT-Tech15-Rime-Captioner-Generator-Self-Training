#!/usr/bin/env bash
# Captioner scoring + bottom-share upsampling.   bash run.sh      (settings: config.sh, key: .env)
#   1 check inputs   2 convert descriptions -> claims (API)   3 rubric score per data point   4 rank + upsample
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/config.sh"
C="$WORK/conversion"; P="$WORK/preds"; T="$WORK/truth_input"; A="$WORK/artifacts"; O="$WORK/selection"
mkdir -p "$C" "$P"

echo "== 1/4 check inputs"
$PY "$ROOT/select/check_inputs.py" --dataset "$DATA" --captions "$CAPTIONS" --captioner "$CAPTIONER_NAME"

if [ "$SKIP_CONVERT" != "1" ]; then
  echo "== 2/4 convert descriptions to claims (frozen converter, OpenRouter API; resumable)"
  # only usable rows: a data point the captioner failed on is "not scored", never scored as an empty description
  $PY - "$CAPTIONS" "$C/input.jsonl" <<'EOF'
import json, sys
n = 0
with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w", encoding="utf-8") as g:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("description") or "").strip() and r.get("status", "ok") == "ok":
            g.write(json.dumps({"clip_id": r["clip_id"], "model": r["model"], "description": r["description"]},
                               ensure_ascii=False) + "\n")
            n += 1
print(f"{n} descriptions to convert")
EOF
  (cd "$ROOT/converter" && $PY convert.py --input "$C/input.jsonl" --db "$C/claims.sqlite" --out "$C/claims.jsonl" --retry-failed)
fi
cp "$C/claims.jsonl" "$P/$CAPTIONER_NAME.jsonl"

if [ "$SKIP_SCORE" != "1" ]; then
  echo "== 3/4 rubric v3: truth + score per data point (judge: $BENCH_JUDGE_BACKEND)"
  export BENCH_DATA_ROOT="$T" BENCH_OUT_ROOT="$A"
  (cd "$ROOT/rubric_v3" && $PY -m scripts.make_clips --dataset "$DATA" --run "$CAPTIONS" --out "$T" \
     && $PY -m scripts.build_gt && $PY -m scripts.score_all --preds "$P" \
     && $PY -m scripts.export_facts --model "$CAPTIONER_NAME" --preds "$P")
fi

echo "== 4/4 rank data points and upsample the lowest (fraction $UPSAMPLE_FRACTION, factor $UPSAMPLE_FACTOR)"
$PY "$ROOT/select/select_upsample.py" --facts "$A/results/fact_results_${CAPTIONER_NAME}_default.jsonl" \
  --captions "$CAPTIONS" --clips "$T/clips.jsonl" --out "$O"
echo "done: $O/scores_sorted.csv, $O/next_round_manifest.csv; benchmark report $A/results/report_v3.md"
