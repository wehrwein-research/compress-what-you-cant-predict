#!/bin/bash
# One 129-frame epoch with random-init weights on a small clip set: checks the
# environment and reports s/iter + peak memory for the GPU the job lands on.
#
# Usage: ./dcvc_uf/submit.sh smoke <clip_dir_name> [model_structure=hts] [batch_size=4]

set -e
. ./dcvc_uf/env.sh

DATA="$1"
STRUCT="${2:-hts}"
BS="${3:-4}"
RUN="$UF_DIR/runs/_smoke_${STRUCT}_bs${BS}_sm${UF_SM}"
rm -rf "$RUN"

"$UF_PY" dcvc_uf/finetune.py \
    --dcvc_dir "$UF_DIR/DCVC" \
    --grad_ckpt \
    --smoke "$RUN/init" \
    --model_structure "$STRUCT" \
    --train_dataset "$UF_DIR/data/$DATA" \
    --save_dir "$RUN" \
    --lambdas 1 768 \
    --batch_size "$BS" \
    -n 4
