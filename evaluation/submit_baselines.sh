#!/bin/sh
# Submit pending eval jobs.
#
# Current batch: test_within baselines for bridge_52wks, madriver_52wks,
# rane_8wks, reef_8wks (28 jobs — all 7 methods x 4 datasets).
# rane_52wks test_within was already done previously (see commented block
# below) and is not redone here. normandy_tide is skipped entirely — it has
# no test_within/ on disk and no saved split config, so its jobs would just
# fail (see commented-out normandy_tide lines below for what would restore
# it once preprocessing/data_split_tool.py is rerun for that dataset).
# This redoes ALL methods for the 4 datasets' test_within split, even ones
# that already had partial results, so everything is on the current code
# (VMAF, etc).
#
# Also fixes a bug in the previous (now-completed) eval_rerun batch: its
# dcvc ip32 reruns for normandy_tide/rane_8wks/reef_8wks were missing
# --dcvc-dir and errored out immediately (still show ip30 results) — the
# test_within dcvc jobs below include --dcvc-dir.
#
# Previously completed batches are commented out below for reference —
# do not delete, only ever add new commented-out sections on top.
#
# Logs: condor_logs/${NAME}/${method}_${dataset}_${split}_{log,out,err}.txt
#
# Usage:
#   cd <repo root on your HTCondor submit node>
#   ./evaluation/submit_baselines.sh
set -e

LOG_DIR=condor_logs
NAME="test_within_5ds"

# Sphere prior artifacts per dataset (used by the h264 hybrids)
BRIDGE_PRIOR=bridge_sphere_prior_v2_20260526T114241
MADRIVER_PRIOR=madriver_sphere_prior
NORMANDY_PRIOR=normandy_sphere_prior_tide_20260508T193048
RANE52_PRIOR=rane_sphere_prior_4gpu_20260426T104912
RANE8_PRIOR=rane_sphere_prior_8wks_20260506T113647
REEF8_PRIOR=reef_sphere_prior_8wks_20260506T125107

DCVC_DIR=${DCVC_DIR}

mkdir -p "${LOG_DIR}/${NAME}"

echo ""
echo "=== HTCondor test_within baselines (4 datasets x 7 methods): 28 jobs, max 10 running at once ==="
echo "  bridge_52wks, madriver_52wks, rane_8wks, reef_8wks (normandy_tide skipped, no test_within data)"
echo "  x baseline_h264, vvc, dcvc, genframe_h264, genresid_h264, residual_h264, residual_vvc"
echo "  Logs: ${LOG_DIR}/${NAME}/"
echo ""
read -p "Submit all 28? (y/n) " response
if [ "$response" != "y" ]; then
    echo "Cancelled."
    exit 0
fi

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = evaluation/run_eval.sh

# Cap concurrency: at most 10 jobs materialized (running/idle) at any time.
max_materialize = 10

request_memory = 32gb
request_gpus = \$(gpus)
request_cpus = \$(cpus)

log    = ${LOG_DIR}/${NAME}/\$(method)_\$(dataset)_\$(split)_log.txt
output = ${LOG_DIR}/${NAME}/\$(method)_\$(dataset)_\$(split)_out.txt
error  = ${LOG_DIR}/${NAME}/\$(method)_\$(dataset)_\$(split)_err.txt
arguments = \$(method) --dataset \$(dataset) --split \$(split) \$(extra)

queue method, dataset, split, cpus, gpus, extra from (
# ============================================================
# Previous batch "eval_rerun" (fully completed as of 2026-07-04,
# no jobs remain in condor_q). Kept commented for reference.
# NOTE: the dcvc ip32 reruns below errored immediately (missing
# --dcvc-dir arg) — they never actually replaced the ip30 results.
# That is fixed in the active test_within dcvc lines further down.
# ============================================================
# vvc (done, already has VMAF via vvc.py do_vmaf=True)
# vvc, bridge_52wks, test_after, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, bridge_52wks, test_dispersed, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, madriver_52wks, test_after, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, madriver_52wks, test_dispersed, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, rane_52wks, test_after, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, rane_52wks, test_dispersed, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, rane_8wks, test_after, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, rane_8wks, test_dispersed, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, reef_8wks, test_after, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, reef_8wks, test_dispersed, 32, 0, --sweep_qp 22 32 42 47 52
# baseline_h264 (done — was missing for madriver, now present)
# baseline_h264, madriver_52wks, test_after, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, madriver_52wks, test_dispersed, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# residual_vvc (done — rerun to add VMAF, residual_vvc.py now calls compute_vmaf)
# residual_vvc, bridge_52wks, test_after, 8, 1, --sweep_qp 22 32 42 47 52 -a ${BRIDGE_PRIOR}:latest
# residual_vvc, bridge_52wks, test_dispersed, 8, 1, --sweep_qp 22 32 42 47 52 -a ${BRIDGE_PRIOR}:latest
# residual_vvc, madriver_52wks, test_after, 8, 1, --sweep_qp 22 32 42 47 52 -a ${MADRIVER_PRIOR}:latest
# residual_vvc, madriver_52wks, test_dispersed, 8, 1, --sweep_qp 22 32 42 47 52 -a ${MADRIVER_PRIOR}:latest
# residual_vvc, rane_52wks, test_after, 8, 1, --sweep_qp 22 32 42 47 52 -a ${RANE52_PRIOR}:latest
# residual_vvc, rane_52wks, test_dispersed, 8, 1, --sweep_qp 22 32 42 47 52 -a ${RANE52_PRIOR}:latest
# residual_vvc, rane_8wks, test_after, 8, 1, --sweep_qp 22 32 42 47 52 -a ${RANE8_PRIOR}:latest
# residual_vvc, rane_8wks, test_dispersed, 8, 1, --sweep_qp 22 32 42 47 52 -a ${RANE8_PRIOR}:latest
# residual_vvc, reef_8wks, test_after, 8, 1, --sweep_qp 22 32 42 47 52 -a ${REEF8_PRIOR}:latest
# residual_vvc, reef_8wks, test_dispersed, 8, 1, --sweep_qp 22 32 42 47 52 -a ${REEF8_PRIOR}:latest
# baseline_h264 (done)
# baseline_h264, normandy_tide, test_after, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, normandy_tide, test_dispersed, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, rane_52wks, test_after, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, rane_52wks, test_dispersed, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, rane_52wks, test_within, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, rane_8wks, test_after, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, rane_8wks, test_dispersed, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, reef_8wks, test_after, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, reef_8wks, test_dispersed, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# genframe_h264 (done)
# genframe_h264, bridge_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
# genframe_h264, bridge_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
# genframe_h264, madriver_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# genframe_h264, madriver_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# genframe_h264, normandy_tide, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest
# genframe_h264, normandy_tide, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest
# genframe_h264, rane_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE52_PRIOR}:latest
# genframe_h264, rane_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE52_PRIOR}:latest
# genframe_h264, rane_8wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
# genframe_h264, rane_8wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
# genframe_h264, reef_8wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
# genframe_h264, reef_8wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
# genresid_h264 (done)
# genresid_h264, bridge_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
# genresid_h264, bridge_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
# genresid_h264, madriver_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# genresid_h264, madriver_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# genresid_h264, normandy_tide, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest
# genresid_h264, normandy_tide, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest
# genresid_h264, rane_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE52_PRIOR}:latest
# genresid_h264, rane_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE52_PRIOR}:latest
# genresid_h264, rane_8wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
# genresid_h264, rane_8wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
# genresid_h264, reef_8wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
# genresid_h264, reef_8wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
# residual_h264 (done)
# residual_h264, bridge_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
# residual_h264, bridge_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
# residual_h264, madriver_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# residual_h264, madriver_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# residual_h264, normandy_tide, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest
# residual_h264, normandy_tide, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest
# residual_h264, rane_52wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE52_PRIOR}:latest
# residual_h264, rane_52wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE52_PRIOR}:latest
# residual_h264, rane_8wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
# residual_h264, rane_8wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
# residual_h264, reef_8wks, test_after, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
# residual_h264, reef_8wks, test_dispersed, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
# dcvc ip32 for datasets that only had ip30 results; --float16 --workers 8 match original runs
# (these errored out — missing --dcvc-dir — and were never redone in this batch)
# dcvc, normandy_tide, test_after, 8, 1, --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
# dcvc, normandy_tide, test_dispersed, 8, 1, --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
# dcvc, rane_8wks, test_after, 8, 1, --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
# dcvc, rane_8wks, test_dispersed, 8, 1, --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
# dcvc, reef_8wks, test_after, 8, 1, --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
# dcvc, reef_8wks, test_dispersed, 8, 1, --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
# ============================================================
# Active batch "test_within_5ds": redo ALL methods on test_within
# for the 5 datasets that never got a full test_within pass
# (rane_52wks test_within was already done above, skip it here).
# ============================================================
baseline_h264, bridge_52wks, test_within, 8, 0, --sweep_qp 26 30 34 38 42 46 50
baseline_h264, madriver_52wks, test_within, 8, 0, --sweep_qp 26 30 34 38 42 46 50
# baseline_h264, normandy_tide, test_within, 8, 0, --sweep_qp 26 30 34 38 42 46 50  # skipped: no test_within/ on disk, no saved split config
baseline_h264, rane_8wks, test_within, 8, 0, --sweep_qp 26 30 34 38 42 46 50
baseline_h264, reef_8wks, test_within, 8, 0, --sweep_qp 26 30 34 38 42 46 50
vvc, bridge_52wks, test_within, 32, 0, --sweep_qp 22 32 42 47 52
vvc, madriver_52wks, test_within, 32, 0, --sweep_qp 22 32 42 47 52
# vvc, normandy_tide, test_within, 32, 0, --sweep_qp 22 32 42 47 52  # skipped: no test_within/ on disk, no saved split config
vvc, rane_8wks, test_within, 32, 0, --sweep_qp 22 32 42 47 52
vvc, reef_8wks, test_within, 32, 0, --sweep_qp 22 32 42 47 52
dcvc, bridge_52wks, test_within, 8, 1, --dcvc-dir ${DCVC_DIR} --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
dcvc, madriver_52wks, test_within, 8, 1, --dcvc-dir ${DCVC_DIR} --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
# dcvc, normandy_tide, test_within, 8, 1, --dcvc-dir ${DCVC_DIR} --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8  # skipped: no test_within/ on disk, no saved split config
dcvc, rane_8wks, test_within, 8, 1, --dcvc-dir ${DCVC_DIR} --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
dcvc, reef_8wks, test_within, 8, 1, --dcvc-dir ${DCVC_DIR} --q-indexes 10 25 40 55 --intra_period 32 --float16 --workers 8
genframe_h264, bridge_52wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
genframe_h264, madriver_52wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# genframe_h264, normandy_tide, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest  # skipped: no test_within/ on disk, no saved split config
genframe_h264, rane_8wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
genframe_h264, reef_8wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
genresid_h264, bridge_52wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
genresid_h264, madriver_52wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# genresid_h264, normandy_tide, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest  # skipped: no test_within/ on disk, no saved split config
genresid_h264, rane_8wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
genresid_h264, reef_8wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
residual_h264, bridge_52wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${BRIDGE_PRIOR}:latest
residual_h264, madriver_52wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${MADRIVER_PRIOR}:latest
# residual_h264, normandy_tide, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${NORMANDY_PRIOR}:latest  # skipped: no test_within/ on disk, no saved split config
residual_h264, rane_8wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${RANE8_PRIOR}:latest
residual_h264, reef_8wks, test_within, 8, 1, --sweep_qp 26 30 34 38 42 46 50 -a ${REEF8_PRIOR}:latest
residual_vvc, bridge_52wks, test_within, 8, 1, --sweep_qp 22 32 42 47 52 -a ${BRIDGE_PRIOR}:latest
residual_vvc, madriver_52wks, test_within, 8, 1, --sweep_qp 22 32 42 47 52 -a ${MADRIVER_PRIOR}:latest
# residual_vvc, normandy_tide, test_within, 8, 1, --sweep_qp 22 32 42 47 52 -a ${NORMANDY_PRIOR}:latest  # skipped: no test_within/ on disk, no saved split config
residual_vvc, rane_8wks, test_within, 8, 1, --sweep_qp 22 32 42 47 52 -a ${RANE8_PRIOR}:latest
residual_vvc, reef_8wks, test_within, 8, 1, --sweep_qp 22 32 42 47 52 -a ${REEF8_PRIOR}:latest
)
EOF

condor_submit $tempf -batch-name "${NAME}"
rm $tempf

echo ""
echo "Submitted cluster ${NAME} (28 jobs, max_materialize=10)."
echo "Logs: ${LOG_DIR}/${NAME}/"
echo "Watch: condor_q -batch-name ${NAME}"
