#!/usr/bin/env bash
# Combined training: the captioner <-> generator RL loop (loop/), started from the two independently trained models
# (captioner models/moss_r1_grpo200 = c1, generator map-v2 ctrl_v2/b/final = g1). Wraps loop/train.
#
#   repro/train_combined.sh STAGE [STAGE ...]
#
#   check        loop/train --check: 4-step self-test with stop + resume, 16 assertions (~10 min, ~$0.04)
#   prepare      build loop/data (records, train 9,151 / test64 / calib200 from sample_10k), the rubric truth and
#                the real-audio measurements; converter preflight; no training
#   alt6k_v2     the run that produced the released combined CAPTIONER c2 (best at step 40, 7.682/10 held out):
#                alternate one captioner step and one generator step, 32-clip batches, lr 2e-5 (~10.3 h budget;
#                it stopped at half-step 41 on the captioner drift guard, as recorded)
#   phased13h    13 h phased run: blocks of 12 captioner steps (generator frozen) then 9 generator steps (captioner
#                frozen); stopped by hand after step 31
#   phased13h_v2 fork of phased13h at step 24 with a stronger KL and half the learning rate (resume-safe keys only);
#                ran to step 124, where the converter API failed (all calls) and the run stopped
#   release      merged release folders of the combined models: c2 (repro/build_captioner_release.py) and g2
#                (best saved combined-loop generator checkpoint with step > 0, chosen on the select64 split:
#                repro/gen/select_g2.sh)
#
# Each run keeps everything in loop/runs/<run>/ (train.log, scores.csv, eval/, ckpt/, best/). Ctrl-C once = finish the
# step, checkpoint, stop; `loop/train --resume <run>` continues. Needs OPENROUTER_API_KEY in rime_grpo/.env
# (converter qwen/qwen3.7-flash; ~$7-9 per run), both GPUs, ~30 GB of disk per run for checkpoints.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
source "$REPO/repro/lib/paths.sh"   # repro/paths.env: where the data and models were downloaded
T="loop/train"
# start models: c1 (merged captioner) and g1 (generator bundle) from RIME_C1 / RIME_G1 when given, else the in-repo
# defaults of loop/configs/default.yaml. A bundle is turned into a loadable checkpoint folder in repro/_work/start/.
START=()
if [[ -n "${RIME_C1:-}" ]]; then START+=(--set "captioner.model=$(realpath "$RIME_C1")"); fi
if [[ -n "${RIME_G1:-}" ]]; then
  g1ck="$(rime_grpo/.venv/bin/python -c "
import sys; sys.path.insert(0, '.')
from pathlib import Path; from repro.lib.gen_bundle import resolve
print(resolve(Path(sys.argv[1]), Path('repro/_work/start'))[0])" "$RIME_G1")"
  START+=(--set "generator.ckpt=$g1ck")
fi

for s in "$@"; do
  case "$s" in
    check)        $T --check "${START[@]+"${START[@]}"}" ;;
    prepare)      [[ -f rime_grpo/data/pools/10k/pool.jsonl ]] || (cd rime_grpo && ./train --prepare-only --sample 10k)
                  $T --prepare-only "${START[@]+"${START[@]}"}" ;;
    alt6k_v2)     $T --config loop/configs/run6k_1pass_safe.yaml --run-name alt6k_v2 "${START[@]+"${START[@]}"}" ;;
    phased13h)    $T --config loop/configs/run13h.yaml --run-name phased13h "${START[@]+"${START[@]}"}" ;;
    phased13h_v2) $T --resume phased13h --from-step 24 --run-name phased13h_v2 \
                     --set captioner.lr=1e-5 --set captioner.beta_raw=0.06 \
                     --set captioner.kl_beta_max=3.0 --set captioner.max_kl_per_tok=0.03 ;;
    release)      rime_grpo/.venv/bin/python repro/build_captioner_release.py --out "$RIME_RELEASE_DIR"
                  bash repro/gen/select_g2.sh ;;
    *) echo "unknown stage $s (see the header of $0)" >&2; exit 2 ;;
  esac
done
[[ $# -ge 1 ]] || { sed -n 2,27p "$0"; exit 2; }
