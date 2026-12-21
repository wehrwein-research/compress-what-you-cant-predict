#!/bin/sh
# Submit webdataset conversion to HTCondor.
# Usage: ./preprocessing/dispatch_wds.sh <input_dir> [output_dir] [extra args forwarded to to_webdataset.py]
# Examples:
#   ./preprocessing/dispatch_wds.sh /path/to/TIMESCALE_DATA/normandy_tide/train
#   ./preprocessing/dispatch_wds.sh /path/to/.../train /path/to/.../train_wds --num_shards 8
#   ./preprocessing/dispatch_wds.sh /path/to/.../train --num_shards 8
set -e

INPUT_DIR=${1:?Usage: $0 <input_dir> [output_dir] [extra args forwarded to to_webdataset.py]}
shift
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
    OUTPUT_DIR=$1
    shift
else
    OUTPUT_DIR=${INPUT_DIR%/train}/train_wds
fi
EXTRA_ARGS="$*"

LOG_DIR=condor_logs
NAME="wds_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${NAME}"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = preprocessing/run_wds.sh
arguments = ${INPUT_DIR} ${OUTPUT_DIR} ${EXTRA_ARGS}

request_memory = 8gb
request_cpus = 4

log = ${LOG_DIR}/${NAME}/log.txt
output = ${LOG_DIR}/${NAME}/out.txt
error = ${LOG_DIR}/${NAME}/err.txt
queue
EOF

echo ""
echo "=== HTCondor WebDataset Conversion ==="
echo "Input:  ${INPUT_DIR}"
echo "Output: ${OUTPUT_DIR}"
echo "Extra:  ${EXTRA_ARGS}"
echo ""
cat $tempf
echo ""
read -p "Submit? (y/n) " response

if [ "$response" = "y" ]; then
    condor_submit $tempf -batch-name $NAME
    echo "Submitted: $NAME"
    echo "Logs: ${LOG_DIR}/${NAME}/"
else
    echo "Cancelled."
fi
rm $tempf
