#!/bin/sh
# Submit train preprocessing to HTCondor as sharded jobs.
# Each shard writes WebDataset tars of up to 25k frames to <output_path>/train_wds/, so
# num_shards ~ total_frames / 25000 gives one tar per job. --jpeg writes flat train/ instead.
# Usage: ./dispatch_train.sh <config.toml> [num_shards] [--jpeg]
set -e

CONFIG=${1:?Usage: $0 <config.toml> [num_shards] [--jpeg]}
SHARDS=${2:-8}
JPEG=${3:-}

LOG_DIR=condor_logs
NAME="train_prepro_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${NAME}"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = preprocessing/run_train.sh
arguments = ${SHARDS} \$(Process) ${CONFIG} ${JPEG}

request_memory = 8gb
request_cpus = 4
request_disk = 20gb

log = ${LOG_DIR}/${NAME}/log_\$(Process).txt
output = ${LOG_DIR}/${NAME}/out_\$(Process).txt
error = ${LOG_DIR}/${NAME}/err_\$(Process).txt
queue ${SHARDS}
EOF

echo ""
echo "=== HTCondor Train Prepro (${SHARDS} shards) ==="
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
