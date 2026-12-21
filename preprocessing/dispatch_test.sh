#!/bin/sh
# Submit test preprocessing to HTCondor.
# Test prepro is fast so runs as a single job (no sharding).
# Usage: ./dispatch_test.sh <config.toml>
set -e

CONFIG=${1:?Usage: $0 <config.toml>}

LOG_DIR=condor_logs
NAME="test_prepro_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${NAME}"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = preprocessing/run_test.sh
arguments = ${CONFIG}

request_memory = 8gb
request_cpus = 4

log = ${LOG_DIR}/${NAME}/log.txt
output = ${LOG_DIR}/${NAME}/out.txt
error = ${LOG_DIR}/${NAME}/err.txt
queue
EOF

echo ""
echo "=== HTCondor Test Prepro ==="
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
