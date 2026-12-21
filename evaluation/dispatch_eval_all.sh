#!/bin/sh
# Submit evaluation across all splits (test_after, test_dispersed, test_within).
# Same args as dispatch_eval.sh, but without --split.
#
# Usage:
#   ./evaluation/dispatch_eval_all.sh <method> [args...]
#
# Examples:
#   ./evaluation/dispatch_eval_all.sh baseline_h264 --dataset bridge_52wks \
#       --sweep_qp 22 26 30 34 38 42
#   ./evaluation/dispatch_eval_all.sh genframe_h264 --dataset bridge_52wks \
#       -a bridge_52wks_small_better_dl_maybe:latest --sweep_qp 22 26 30 34 38 42
set -e

METHOD="$1"
shift
EXTRA_ARGS="$@"
SPLITS="test_after test_dispersed test_within"

LOG_DIR=condor_logs
TS=$(date '+%Y%m%dT%H%M%S')
NAME="eval_${METHOD}_all_${TS}"
mkdir -p "${LOG_DIR}/${NAME}"

echo ""
echo "=== HTCondor Eval: ${METHOD} x 3 splits ==="
for SPLIT in $SPLITS; do
    echo "  ${SPLIT}: ${METHOD} --split ${SPLIT} ${EXTRA_ARGS}"
done
echo ""
read -p "Submit all 3? (y/n) " response

if [ "$response" != "y" ]; then
    echo "Cancelled."
    exit 0
fi

for SPLIT in $SPLITS; do
    tempf=$(mktemp)
    cat > $tempf << EOF
universe = vanilla
executable = evaluation/run_eval.sh
arguments = ${METHOD} --split ${SPLIT} ${EXTRA_ARGS}

request_memory = 32gb
request_gpus = 1
request_cpus = 8

log = ${LOG_DIR}/${NAME}/${SPLIT}_log.txt
output = ${LOG_DIR}/${NAME}/${SPLIT}_out.txt
error = ${LOG_DIR}/${NAME}/${SPLIT}_err.txt
queue
EOF
    condor_submit $tempf -batch-name "${NAME}_${SPLIT}"
    rm $tempf
done

echo "Submitted: $NAME"
echo "Logs: ${LOG_DIR}/${NAME}/"
