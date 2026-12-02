#!/usr/bin/env bash
# g2 (the combined-loop generator release) = the generator the combined loop itself exported as its best:
# <run>/best/generator, chosen by the loop during training as the highest held-out generator score (DSP relevance on
# loop/data/test64.txt; see <run>/scores.csv and <run>/best/generator_info.json). Run used: alt6k_v2 (the only
# combined run whose best generator is not the step-0 model). No new evaluation is run here.
#   repro/gen/select_g2.sh [RUN]          (default RUN=alt6k_v2) -> release/generator_g2_combined
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$R/rime_grpo/.venv/bin/python"
RUN="${1:-alt6k_v2}"
D="$R/loop/runs/$RUN"
[ -f "$D/best/generator/ema.pt" ] || { echo "no $D/best/generator (run the combined loop first)" >&2; exit 1; }
"$PY" - "$D" <<'PYEOF'
import csv, json, sys
from pathlib import Path
d = Path(sys.argv[1])
info = json.loads((d / "best" / "generator_info.json").read_text())
print(f"best generator of {d.name}: loop step {info['step']} (step_AB {info['step_AB']}), {info['metric']} "
      f"{info['score']} (change from step 0 {info['change_from_start']['delta']:+.4f} "
      f"[{info['change_from_start']['lo']:+.4f}, {info['change_from_start']['hi']:+.4f}], n={info['change_from_start']['n']}), "
      f"CER {info['cer']}")
for row in csv.DictReader(open(d / "scores.csv")):
    if row["step_AB"] == "step_AB":
        continue
    if float(row["step_AB"]) == float(info["step_AB"]):
        print("scores.csv row:", {k: row[k] for k in ("step_AB", "generator_dsp_relevance", "generator_change_from_start",
              "generator_change_from_start_lo", "generator_change_from_start_hi", "generator_cer", "generator_is_best")})
PYEOF
"$PY" "$R/repro/gen/build_bundle.py" --src "$D/best/generator" --name generator_g2_combined \
  --card "$R/repro/gen/cards/generator_g2_combined.json" --out-root "${RIME_RELEASE_DIR:-$R/release}"
