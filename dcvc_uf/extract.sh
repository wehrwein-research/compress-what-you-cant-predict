#!/bin/bash
# Extract fine-tuning clips for one dataset on a CPU node.
#
# Frames are written to the job's local scratch dir and packed into a single
# $UF_DIR/data/<dataset>.tar, so NFS sees one large file instead of ~250k JPEGs.
#
# Usage: ./dcvc_uf/submit.sh -g 0 -c 16 extract <dataset> [extract_clips.py args...]

set -e
source ./.env

DATASET="$1"
shift

UF_DIR=${UF_DIR:-path/to/DCVC-UF}
LOCAL="${_CONDOR_SCRATCH_DIR:?not in a condor job}/clips"

uv run dcvc_uf/extract_clips.py "preprocessing/configs/${DATASET}.toml" \
    --dst "$LOCAL/$DATASET" \
    --workers 16 "$@"

tar cf "$UF_DIR/data/${DATASET}.tar.part" -C "$LOCAL" "$DATASET"
mv "$UF_DIR/data/${DATASET}.tar.part" "$UF_DIR/data/${DATASET}.tar"
