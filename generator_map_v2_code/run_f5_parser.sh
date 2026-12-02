#!/usr/bin/env bash
# The rule parser v3 and the flow-matching generator (SPRING_F5 + Parler's Flan-T5), one command, resumable.
#   bash run_f5_parser.sh --smoke             # every stage of both on tiny data (~30 min)
#   bash run_f5_parser.sh                     # the real run (~5 h on the RTX 5000 Ada; run it again after a stop)
#   bash run_f5_parser.sh --only parser3      # one of them (parser3 | f5)
#   bash run_f5_parser.sh --report            # only the cross-method report
#   bash run_f5_parser.sh --force f5:probe    # redo a stage and every stage after it
# Folders: generator_parser3 (parser), generator_f5 (generator). Shared evaluation and runner: generator_methods.
# Reports: generator_parser3/reports/p3_v1.md, generator_f5/reports/f5_v1.md,
#          generator_methods/reports/f5_parser_v1.md (every arm next to Parler / RAFT, raw and with DSP).
set -u
cd "$(dirname "$0")"
CONFIG=generator_methods/configs/f5_parser.json
ARGS=()
for a in "$@"; do
  if [ "$a" = "--smoke" ]; then CONFIG=generator_methods/configs/smoke_f5_parser.json; else ARGS+=("$a"); fi
done
if [ ! -x generator_benchmark/envs/f5/bin/python ]; then
  echo "== building the F5 environment (generator_benchmark/envs/f5)"
  venv/bin/python generator_benchmark/setup_envs.py f5 || exit 1
fi
mkdir -p logs_round1
LOG="logs_round1/f5_parser_$(basename "$CONFIG" .json)_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1
echo "== $(date '+%F %T') run_f5_parser.sh $*  (config $CONFIG, log $LOG)"
venv/bin/python generator_methods/run.py --config "$CONFIG" "${ARGS[@]}"
rc=$?
echo "== $(date '+%F %T') finished with exit code $rc; log $LOG"
exit $rc
