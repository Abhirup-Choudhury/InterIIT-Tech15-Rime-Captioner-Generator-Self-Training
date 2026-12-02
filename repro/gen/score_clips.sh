#!/usr/bin/env bash
# Per-clip generator score for upsampling (no API): render k=2 (NFE 32, fixed seeds) -> DSP stage ->
# generator_eval profile nojudge (DSP-measured relevance checks + ASR CER) -> OUT.csv clip_id,generator_score,...
#   GPU=0 repro/gen/score_clips.sh --generator DIR --clips LIST.txt --out DIR --csv OUT.csv
# Items = the listed clip ids from loop/data/records.jsonl (reference description + transcript).
# generator_score = per-item total on generator_eval's point scale (relevance 5 x share + diversity 2 x speakers/10 +
# 1 - CER); with k=2 and no judge the diversity part is ~0 and relevance covers the measured checks only.
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$R/rime_grpo/.venv/bin/python"
GEN=""; CLIPS=""; OUT=""; CSV=""
while [ $# -gt 0 ]; do
  case "$1" in
    --generator) GEN="$2"; shift 2;;
    --clips) CLIPS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --csv) CSV="$2"; shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$GEN" ] && [ -n "$CLIPS" ] && [ -n "$OUT" ] && [ -n "$CSV" ] || { echo "need --generator --clips --out --csv" >&2; exit 2; }
mkdir -p "$OUT"
"$PY" "$R/repro/gen/make_gen_items.py" --clips "$CLIPS" --out "$OUT/items.jsonl"
"$PY" "$R/repro/gen/evaluate_generators.py" --generator "gen=$GEN" --items "$OUT/items.jsonl" --out "$OUT" \
  --k 2 --profile nojudge --gpu "${GPU:-0}"
"$PY" - "$OUT/per_item.csv" "$CSV" <<'PYEOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["clip_id", "generator_score", "relevance", "intelligibility", "cer"])
    for r in rows:
        w.writerow([r["item_id"], r["gen_total"], r["gen_relevance"], r["gen_intelligibility"], r["gen_cer"]])
print(f"wrote {sys.argv[2]} ({len(rows)} clips)")
PYEOF
