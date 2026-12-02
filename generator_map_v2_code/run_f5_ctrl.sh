#!/usr/bin/env bash
# DSP's pauses and pitch inside F5 (generator_f5_ctrl), one command, resumable. In order:
#   part 1 (no training): check -> templates (RAFT-A raw + DSP renders) -> pool -> probe_sdedit (SDEdit of DSP-edited
#                         clips at each noise level, references matched to the described pitch)
#   part 2 (Phase 2):     maps -> pitchnet -> train_a -> train_b (flow + consistency loss) -> probe_ctrl -> pick
#                         -> eval (both picks, 100 x 4, DSP recording groups only) -> report
#   bash run_f5_ctrl.sh --v2 [--smoke]       # version 2 (generator_f5_ctrl/configs/ctrl_v2.json): map v2 with breaths and
#                                            # pitch extremes, the stronger consistency loss, the guidance remedies; warm
#                                            # start from v1's checkpoint (~4 h: maps, 2,000 training steps, probes, eval)
#   bash run_f5_ctrl.sh --gpu 2 ...          # run on GPU 2 (sets CUDA_VISIBLE_DEVICES; every subprocess inherits it)
#   bash run_f5_ctrl.sh --smoke              # every stage on tiny data; the check runs one REAL-size training step (VRAM)
#   bash run_f5_ctrl.sh                      # the real run (~7-8 h on the RTX 5000 Ada; run it again after a stop)
#   bash run_f5_ctrl.sh --report             # only the reports
#   bash run_f5_ctrl.sh --force f5ctrl:maps  # redo a stage and every stage after it
# Reuses generator_f5's f5_v1 run (checkpoint full/s1500, mel cache, duration predictor, probes, evals).
# Reports: generator_f5_ctrl/reports/ctrl_v1.md, generator_methods/reports/f5_ctrl_v1.md.
set -u
cd "$(dirname "$0")"
SMOKE=0; V2=0; GPU=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1 ;;
    --v2) V2=1 ;;
    --gpu) GPU="$2"; shift ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done
if [ $V2 = 1 ]; then
  CONFIG=generator_methods/configs/f5_ctrl_v2.json; [ $SMOKE = 1 ] && CONFIG=generator_methods/configs/smoke_f5_ctrl_v2.json
else
  CONFIG=generator_methods/configs/f5_ctrl.json; [ $SMOKE = 1 ] && CONFIG=generator_methods/configs/smoke_f5_ctrl.json
fi
if [ -n "$GPU" ]; then export CUDA_VISIBLE_DEVICES="$GPU"; fi
if [ ! -x generator_benchmark/envs/f5/bin/python ]; then
  echo "== building the F5 environment (generator_benchmark/envs/f5)"
  venv/bin/python generator_benchmark/setup_envs.py f5 || exit 1
fi
mkdir -p logs_round1
LOG="logs_round1/f5_ctrl_$(basename "$CONFIG" .json)_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1
echo "== $(date '+%F %T') run_f5_ctrl.sh  (config $CONFIG, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}, log $LOG)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/   gpu /' 
venv/bin/python generator_methods/run.py --config "$CONFIG" ${ARGS[@]+"${ARGS[@]}"}
rc=$?
echo "== $(date '+%F %T') finished with exit code $rc; log $LOG"
exit $rc
