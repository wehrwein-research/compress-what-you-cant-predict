#!/bin/sh
# Submit a VIRAT single-method evaluation to HTCondor (H100).
#
# Usage:
#   ./evaluation/dispatch_eval_virat.sh <method> [args...]
#
# Examples:
#   ./evaluation/dispatch_eval_virat.sh baseline_h264 --dataset /path/to/virat --virat \
#       --split all --limit_frames 600 --sweep_qp 36 38 40 42 -o results/bl.json
set -e

LOG_DIR=condor_logs
METHOD="$1"
NAME="eval_virat_${METHOD}_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${NAME}"

EVAL_ARGS="$*"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = evaluation/run_eval_virat.sh
arguments = ${EVAL_ARGS}

request_memory = 32gb
request_gpus = 1
request_cpus = 8

log = ${LOG_DIR}/${NAME}/log.txt
output = ${LOG_DIR}/${NAME}/out.txt
error = ${LOG_DIR}/${NAME}/err.txt
queue
EOF

echo ""
echo "=== HTCondor VIRAT Eval Job: ${METHOD} ==="
cat $tempf
echo ""
read -p "Submit? (y/n) " response

if [ "$response" = "y" ]; then
    condor_submit $tempf -batch-name $NAME
    echo "Submitted: $NAME"
    echo "Logs: ${LOG_DIR}/${NAME}/"
else
    echo "Cancelled."
fi
rm $tempf
