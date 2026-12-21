#!/bin/sh
# Submit test_within clip extraction to HTCondor.
# Reads total_clips and frames_per_clip from [test_dispersed] in the config.
# Usage: ./dispatch_test_within.sh <config.toml>
set -e

CONFIG=${1:?Usage: $0 <config.toml>}

LOG_DIR=condor_logs
NAME="test_within_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${NAME}"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = preprocessing/run_test_within.sh
arguments = ${CONFIG}

request_memory = 8gb
request_cpus = 4

log = ${LOG_DIR}/${NAME}/log.txt
output = ${LOG_DIR}/${NAME}/out.txt
error = ${LOG_DIR}/${NAME}/err.txt
queue
EOF

echo ""
echo "=== HTCondor Test Within ==="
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
