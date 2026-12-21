#!/bin/bash
# Evaluate DCVC-UF on one dataset split.
#
# Usage: ./dcvc_uf/submit.sh [--h100] eval <dataset> <split> [run_name] [eval_uf.py args...]
#   run_name omitted or '-' -> released checkpoint; otherwise $UF_DIR/runs/<run_name>/ckpt.pth.tar
#
# Examples:
#   ./dcvc_uf/submit.sh --h100 eval rane_52wks test_after
#   ./dcvc_uf/submit.sh --h100 eval rane_52wks test_after uf_hts_rane_52wks

set -e
. ./dcvc_uf/env.sh
[ -n "$DATA_CACHE" ] && mkdir -p "$DATA_CACHE"

DATASET="$1"
SPLIT="$2"
RUN="${3:--}"
shift 3 || shift $#

extra=()
if [ "$RUN" != "-" ]; then
    extra=(--model-p "$UF_DIR/runs/$RUN/ckpt.pth.tar" --tag "ft_${RUN#uf_*_}")
fi

# Copy the split to local SSD once instead of reading 50k JPEGs over NFS.
# The path is the same on every node, so the symlinks in the persistent
# eval_work dir stay valid if the job is rescheduled elsewhere.
LOCAL="$DATA_CACHE/uf_eval/$DATASET"
(
    flock 9
    if [ ! -f "$LOCAL/$SPLIT.done" ]; then
        rm -rf "$LOCAL/$SPLIT"
        mkdir -p "$LOCAL"
        tar -C "data/timescale/$DATASET" -cf - "$SPLIT" \
            | tar -C "$LOCAL" -xf -
        touch "$LOCAL/$SPLIT.done"
    fi
) 9>"$DATA_CACHE/uf_eval_${DATASET}_${SPLIT}.lock"

uv run python dcvc_uf/eval_uf.py \
    --dataset "$LOCAL" --split "$SPLIT" \
    --uf-dir "$UF_DIR" --uf-python "$UF_PY" \
    --intra_period 32 \
    "${extra[@]}" "$@"
