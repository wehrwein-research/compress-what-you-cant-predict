#!/bin/sh
# Submit per-video alignment estimation to HTCondor as sharded jobs.
# Usage: ./dispatch_drift_table.sh <config.toml> <out_dir> [num_shards] [masks.toml]
# Then: uv run preprocessing/drift_resolve.py <config.toml> <out_dir>
set -e

CONFIG=${1:?Usage: $0 <config.toml> <out_dir> [num_shards]}
OUT_DIR=${2:?Usage: $0 <config.toml> <out_dir> [num_shards] [masks.toml]}
SHARDS=${3:-32}
MASKS=${4:+--masks $4}

LOG_DIR=condor_logs
NAME="drift_table_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${NAME}"

tempf=$(mktemp)
cat > $tempf << EOT
universe = vanilla
executable = preprocessing/run_drift_table.sh
arguments = ${SHARDS} \$(Process) ${CONFIG} ${OUT_DIR} ${MASKS}
accounting_group = research_wehrwein

request_memory = 4gb
request_cpus = 2

log = ${LOG_DIR}/${NAME}/log_\$(Process).txt
output = ${LOG_DIR}/${NAME}/out_\$(Process).txt
error = ${LOG_DIR}/${NAME}/err_\$(Process).txt
queue ${SHARDS}
EOT

echo ""
echo "=== HTCondor Drift Table (${SHARDS} shards) ==="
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
