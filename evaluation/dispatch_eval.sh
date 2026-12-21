#!/bin/sh
# Submit a single-method evaluation to HTCondor (H100).
#
# Usage:
#   ./evaluation/dispatch_eval.sh <method> [args...]
#
# Examples:
#   ./evaluation/dispatch_eval.sh baseline_h264 --dataset /path/to/bridge_52wks --split test_dispersed \
#       --fps 1.0 --sweep_qp 22 26 30 34 38 42 -o results/baseline_h264.json
#   ./evaluation/dispatch_eval.sh genframe_h264 --dataset /path/to/bridge_52wks --split test_dispersed \
#       --fps 1.0 -a run_name:latest --sweep_qp 22 26 30 34 38 42 -o results/genframe_h264.json
set -e

LOG_DIR=condor_logs
METHOD="$1"
NAME="eval_${METHOD}_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${NAME}"

EVAL_ARGS="$*"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = evaluation/run_eval.sh
arguments = ${EVAL_ARGS}
accounting_group = research_wehrwein

request_memory = 32gb
request_gpus = 1
request_cpus = 8

log = ${LOG_DIR}/${NAME}/log.txt
output = ${LOG_DIR}/${NAME}/out.txt
error = ${LOG_DIR}/${NAME}/err.txt
queue
EOF

echo ""
echo "=== HTCondor Eval Job: ${METHOD} ==="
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
