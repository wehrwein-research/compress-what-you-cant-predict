#!/bin/bash
# Fine-tune DCVC-UF on one dataset. Resumes automatically from the latest
# status_epo*.pth.tar in the run dir, so a preempted job can just be resubmitted.
#
# Usage: ./dcvc_uf/submit.sh finetune <dataset> [model_structure=hts] [extra finetune.py args...]

set -e
. ./dcvc_uf/env.sh

DATASET="$1"
STRUCT="${2:-hts}"
shift 2 || shift $#

# train from local scratch: one sequential read of the tar instead of
# re-reading ~250k JPEGs over NFS every epoch
DATA="$UF_DIR/data/$DATASET"
if [ -f "$DATA.tar" ]; then
    tar xf "$DATA.tar" -C "${_CONDOR_SCRATCH_DIR:?not in a condor job}"
    DATA="$_CONDOR_SCRATCH_DIR/$DATASET"
fi

"$UF_PY" dcvc_uf/finetune.py \
    --dcvc_dir "$UF_DIR/DCVC" \
    --grad_ckpt \
    --model_structure "$STRUCT" \
    --model_path_i "$UF_DIR/checkpoints/cvpr2026_image.pth.tar" \
    --pretrain_path "$UF_DIR/checkpoints/cvpr2026_video_${STRUCT}.pth.tar" \
    --train_dataset "$DATA" \
    --save_dir "$UF_DIR/runs/uf_${STRUCT}_${DATASET}" \
    --lambdas 1 768 \
    --batch_size 4 \
    -n 6 \
    "$@"
