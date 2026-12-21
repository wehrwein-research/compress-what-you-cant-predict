#!/bin/sh
set -e

INPUT_DIR=$1
OUTPUT_DIR=$2
shift 2

echo "=== WebDataset Conversion ==="
echo "Input:  $INPUT_DIR"
echo "Output: $OUTPUT_DIR"
echo "Extra:  $*"
echo ""

.venv/bin/python -u preprocessing/to_webdataset.py "$INPUT_DIR" "$OUTPUT_DIR" "$@"
