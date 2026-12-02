#!/usr/bin/env bash
# Generator ablations of round 1, stage 1 (generator_ablations; run 1-2 Dec): four jobs IN PARALLEL, resumable.
#   GPU A (default 1): sweep   no-training sampler options on the v2 breath-map model -> the best -> shared eval
#                      grow    test A1, GROW-RL (~6 h) -> probes of its checkpoints -> the best -> shared eval
#   GPU B (default 2): supb    test B, references in training (~1.5 h) -> probes -> shared eval
#                      growffn test C, Grow-FFN G-Freeze from SPRING_F5 (~3 h) -> probes -> shared eval
# then generator_ablations/reports/night.md: every candidate next to the stored baselines on the measured checks + CER +
# voices (judge off: the "nojudge" profile).
#   bash run_ablations.sh --smoke            # every stage of every job on tiny data (~30-40 min)
#   bash run_ablations.sh                    # the night
#   bash run_ablations.sh --gpus 1 2         # which GPUs (A B)
#   bash run_ablations.sh --only grow        # one job (sweep grow supb growffn)
#   bash run_ablations.sh --report           # only night.md
set -u
cd "$(dirname "$0")"
SMOKE=0; GA=1; GB=2; ONLY=""; REPORT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1 ;;
    --gpus) GA="$2"; GB="$3"; shift 2 ;;
    --only) ONLY="$2"; shift ;;
    --report) REPORT=1 ;;
  esac
  shift
done
mkdir -p logs_round1
STAMP=$(date +%Y%m%d_%H%M)
PRE=""; [ $SMOKE = 1 ] && PRE="smoke_"
run_job () {   # job gpu
  local LOG="logs_round1/r2_${PRE}$1_${STAMP}.log"
  echo "== $(date '+%F %T') job $1 on GPU $2, log $LOG"
  CUDA_VISIBLE_DEVICES=$2 venv/bin/python generator_methods/run.py --config "generator_methods/configs/${PRE}r2_$1.json" > "$LOG" 2>&1
  echo "== $(date '+%F %T') job $1 finished with exit code $?  (log $LOG)"
}
if [ $REPORT = 0 ]; then
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/   gpu /'
  for J in sweep grow supb growffn; do
    [ -n "$ONLY" ] && [ "$ONLY" != "$J" ] && continue
    case $J in sweep|grow) G=$GA ;; *) G=$GB ;; esac
    run_job $J $G &
    sleep 20
  done
  wait
fi
(cd generator_ablations && ../venv/bin/python -m r2.night $([ $SMOKE = 1 ] && echo --smoke) 2>&1 | tail -40)
