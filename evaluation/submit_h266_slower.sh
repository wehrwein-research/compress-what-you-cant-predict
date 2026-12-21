#!/bin/sh
# Submit the native OpenH266 eval methods on rane_52wks at preset "slower",
# parallelized over QP: one HTCondor job per (method, QP) pair.
#
# Why a separate script from submit_h266.sh: at preset 4 a single job that
# sweeps all 5 QPs serially is ~5x the wall clock of the preset-0 runs times
# the preset penalty. residual_h266 already took 8h at preset 0, so the serial
# form is not viable. Splitting on QP gives a 5x speedup for free — the QP
# points are independent.
#
# PRESET 4 == VVENC_SLOWER == the 'slower' preset vvc.py uses for the FFmpeg
# libvvenc baseline, so these numbers are the apples-to-apples comparison.
#
# PREREQUISITE — libvvenc.so must be built from source that has the preset fix.
# vvenc commit 9eb0635 hardcoded `vvenc_init_preset(config, 0)`, pinning every
# encode to FASTER no matter what --preset said. 686f669 removed that line.
# run_eval.sh only builds when libvvenc.so is absent, so without a manual
# rebuild this whole sweep silently re-runs at preset 0. To rebuild by hand
# (the head node has no make/cmake/gcc, so you need an exec node shell):
#   condor_submit -i -a 'accounting_group=research_wehrwein' -a 'request_cpus=16'
#   cd <repo root on your HTCondor submit node>
#   cd vvenc && make shared -j$(nproc) && cd ..
# This script hard-fails below if the .so looks stale.
#
# Each job writes its own shard so the parallel jobs cannot clobber each other:
#   $TIMESCALE_RESULTS/h266_slower_shards/<method>_qp<qp>.json
# Merge them into the canonical per-method json when the batch finishes:
#   uv run evaluation/merge_qp_shards.py
#
# Logs: condor_logs/${NAME}/${method}_qp${qp}_{log,out,err}.txt
#
# Usage:
#   cd <repo root on your HTCondor submit node>
#   ./evaluation/submit_h266_slower.sh          # prompts before submitting
#   yes | ./evaluation/submit_h266_slower.sh    # non-interactive
set -e

LOG_DIR=condor_logs
NAME="h266_rane52_slower"
DATASET=rane_52wks
SPLIT=test_within
PRESET=4
PRESET_NAME=slower

RESULTS=results
SHARD_DIR="${RESULTS}/h266_slower_shards"

# Sphere prior artifact used by the three model-based hybrids.
RANE52_PRIOR=rane_sphere_prior_4gpu_20260426T104912

# H.266 QP sweep — same points as the preset-0 run so the two are comparable.
QPS="22 32 42 47 52"

METHODS="baseline_h266 genframe_h266 residual_h266 genresid_h266"

mkdir -p "${LOG_DIR}/${NAME}" "${SHARD_DIR}"

# Build the queue rows: one per (method, QP).
rows=""
njobs=0
for method in $METHODS; do
    case "$method" in
        baseline_h266) gpus=0; model=""; tag="" ;;
        *)             gpus=1; model=" -a ${RANE52_PRIOR}:latest"; tag="_${RANE52_PRIOR}" ;;
    esac
    for qp in $QPS; do
        # Shard name mirrors resolve_output()'s canonical name plus _qp<N>, so
        # merge_qp_shards.py recovers the canonical name by stripping the suffix.
        out="${SHARD_DIR}/${DATASET}_${SPLIT}_${method}${tag}_${PRESET_NAME}_qp${qp}.json"
        extra="--sweep_qp ${qp} --preset ${PRESET}${model} -o ${out}"
        rows="${rows}${method}, ${qp}, ${gpus}, ${extra}
"
        njobs=$((njobs + 1))
    done
done

echo ""
echo "=== HTCondor OpenH266 run @ preset ${PRESET} (${PRESET_NAME}) ==="
echo "  Dataset: ${DATASET}/${SPLIT}"
echo "  Methods: ${METHODS}"
echo "  QP sweep: ${QPS}   (one job per method x QP)"
echo "  Jobs: ${njobs}"
echo "  Shards: ${SHARD_DIR}/"
echo "  Logs: ${LOG_DIR}/${NAME}/"
echo ""

# Guard against the silent-preset-0 failure: the .so must exist, must be newer
# than the source it was built from, and that source must not still carry the
# hardcoded FASTER override.
VVENC_SO=vvenc/lib/release-shared/libvvenc.so
VVENC_SRC=vvenc/source/Lib/vvenc/vvencCfg.cpp
stale=""
if [ ! -e "$VVENC_SO" ]; then
    stale="libvvenc.so is missing"
elif grep -q 'vvenc_init_preset(config, (vvencPresetMode)0)' "$VVENC_SRC"; then
    stale="$VVENC_SRC still hardcodes preset FASTER"
elif [ "$VVENC_SRC" -nt "$VVENC_SO" ]; then
    stale="$VVENC_SRC is newer than $VVENC_SO"
fi

if [ -n "$stale" ]; then
    echo "  !! ${stale}."
    echo "  !! Every job would silently run at preset 0. Rebuild first:"
    echo "  !!   condor_submit -i -a 'accounting_group=research_wehrwein' -a 'request_cpus=16'"
    echo "  !!   cd vvenc && make shared -j\$(nproc) && cd .."
    echo ""
    exit 1
fi
echo "  vvenc: preset fix present, .so built $(date -r "$VVENC_SO" '+%Y-%m-%d %H:%M')"
echo ""
read -p "Submit all ${njobs}? (y/n) " response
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
request_cpus = 16

log    = ${LOG_DIR}/${NAME}/\$(method)_qp\$(qp)_log.txt
output = ${LOG_DIR}/${NAME}/\$(method)_qp\$(qp)_out.txt
error  = ${LOG_DIR}/${NAME}/\$(method)_qp\$(qp)_err.txt
arguments = \$(method) --dataset ${DATASET} --split ${SPLIT} \$(extra)

queue method, qp, gpus, extra from (
${rows})
EOF

condor_submit $tempf -batch-name "${NAME}"
rm $tempf

echo ""
echo "Submitted ${NAME} (${njobs} jobs)."
echo "Watch:  condor_q -batch-name ${NAME}"
echo "Merge:  uv run evaluation/merge_qp_shards.py"
