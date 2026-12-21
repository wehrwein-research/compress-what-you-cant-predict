#!/bin/sh
# Submit the native OpenH266 eval methods on rane_52wks.
#
# Methods (added in #37 "Open h266"):
#   baseline_h266   — pure H.266 codec, no model
#   genframe_h266   — generated I-frames
#   residual_h266   — residual-only
#   genresid_h266   — gen I-frame + residual
#
# Each method is a SEPARATE HTCondor queue row, so a failure in one does not stop
# the others — the batch runs to completion regardless.
#
# Requires a vvenc built from the current submodule pin. A stale libvvenc.so is
# missing the encoder hang fix and runs ~34x slower, see docs/h266_eval_bugs.md.
#
# Logs: condor_logs/${NAME}/${method}_${dataset}_${split}_{log,out,err}.txt
#
# Usage:
#   cd <repo root on your HTCondor submit node>
#   ./evaluation/submit_h266.sh          # prompts before submitting
#   yes | ./evaluation/submit_h266.sh    # non-interactive
set -e

LOG_DIR=condor_logs
NAME="h266_rane52_v4"
DATASET=rane_52wks
SPLIT=test_within

# Sphere prior artifact used by the three model-based hybrids.
RANE52_PRIOR=rane_sphere_prior_4gpu_20260426T104912

# H.266 QP sweep — mirrors vvc.py / residual_vvc in submit_baselines.sh.
QP="22 32 42 47 52"

mkdir -p "${LOG_DIR}/${NAME}"

echo ""
echo "=== HTCondor OpenH266 run (4 methods x ${DATASET}/${SPLIT}): 4 jobs ==="
echo "  baseline_h266, genframe_h266, residual_h266, genresid_h266"
echo "  QP sweep: ${QP}"
echo "  Logs: ${LOG_DIR}/${NAME}/"
echo ""
read -p "Submit all 4? (y/n) " response
if [ "$response" != "y" ]; then
    echo "Cancelled."
    exit 0
fi

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = evaluation/run_eval.sh
accounting_group = research_wehrwein

request_memory = 32gb
request_gpus = \$(gpus)
request_cpus = \$(cpus)

log    = ${LOG_DIR}/${NAME}/\$(method)_\$(dataset)_\$(split)_log.txt
output = ${LOG_DIR}/${NAME}/\$(method)_\$(dataset)_\$(split)_out.txt
error  = ${LOG_DIR}/${NAME}/\$(method)_\$(dataset)_\$(split)_err.txt
arguments = \$(method) --dataset \$(dataset) --split \$(split) \$(extra)

queue method, dataset, split, cpus, gpus, extra from (
baseline_h266, ${DATASET}, ${SPLIT}, 32, 0, --sweep_qp ${QP}
genframe_h266, ${DATASET}, ${SPLIT}, 32, 1, --sweep_qp ${QP} -a ${RANE52_PRIOR}:latest
residual_h266, ${DATASET}, ${SPLIT}, 32, 1, --sweep_qp ${QP} -a ${RANE52_PRIOR}:latest
genresid_h266, ${DATASET}, ${SPLIT}, 32, 1, --sweep_qp ${QP} -a ${RANE52_PRIOR}:latest
)
EOF

condor_submit $tempf -batch-name "${NAME}"
rm $tempf

echo ""
echo "Submitted cluster ${NAME} (4 jobs)."
echo "Logs: ${LOG_DIR}/${NAME}/"
echo "Watch: condor_q -batch-name ${NAME}"
