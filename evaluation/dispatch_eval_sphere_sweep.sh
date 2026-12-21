#!/bin/sh
# Submit the sphere-prior eval sweep to HTCondor.
#
# Submits 18 jobs:  2 artifacts × 3 methods × 3 splits.
#   artifacts: madriver_sphere_prior, bridge_sphere_prior   (with :latest)
#   methods:   genresid_h264, genframe_h264, residual_h264
#   splits:    test_within, test_after, test_dispersed
#
# Usage:  ./evaluation/dispatch_eval_sphere_sweep.sh
set -e

LOG_DIR=condor_logs
TS=$(date '+%Y%m%dT%H%M%S')
NAME="eval_sphere_sweep_${TS}"
mkdir -p "${LOG_DIR}/${NAME}"

FPS=30.0
SWEEP_QP="26 30 34 38 42 46 50"
METHODS="genresid_h264 genframe_h264 residual_h264"
SPLITS="test_within test_after test_dispersed"
PAIRS="madriver_sphere_prior:madriver_52wks bridge_sphere_prior:bridge_52wks"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = evaluation/run_eval.sh

request_memory = 32gb
request_gpus = 1
request_cpus = 8

EOF

for pair in $PAIRS; do
    artifact="${pair%:*}"
    dataset="${pair#*:}"
    for method in $METHODS; do
        for split in $SPLITS; do
            tag="${artifact}_${method}_${split}"
            cat >> $tempf << EOF
arguments = ${method} --dataset ${dataset} --split ${split} -a ${artifact}:latest --fps ${FPS} --sweep_qp ${SWEEP_QP}
log = ${LOG_DIR}/${NAME}/${tag}_log.txt
output = ${LOG_DIR}/${NAME}/${tag}_out.txt
error = ${LOG_DIR}/${NAME}/${tag}_err.txt
queue

EOF
        done
    done
done

echo ""
echo "=== HTCondor Sphere Prior Sweep: 2 artifacts × 3 methods × 3 splits = 18 jobs ==="
echo "  fps=${FPS}  QP=${SWEEP_QP}"
echo ""
for pair in $PAIRS; do
    artifact="${pair%:*}"
    dataset="${pair#*:}"
    for method in $METHODS; do
        for split in $SPLITS; do
            echo "  ${artifact}:latest  ${method}  ${dataset}/${split}"
        done
    done
done
echo ""
read -p "Submit all 18? (y/n) " response

if [ "$response" = "y" ]; then
    condor_submit $tempf -batch-name $NAME
    echo "Submitted: $NAME"
    echo "Logs: ${LOG_DIR}/${NAME}/"
else
    echo "Cancelled."
fi
rm $tempf
