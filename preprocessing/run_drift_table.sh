#!/bin/sh
set -e

WORLD_SIZE=$1
SHARD=$2
CONFIG=$3
OUT_DIR=$4
shift 4

echo "=== Drift Table ==="
echo "Shard: $SHARD / $WORLD_SIZE"
echo "Config: $CONFIG"
echo ""

.venv/bin/python preprocessing/drift_table.py "$WORLD_SIZE" "$SHARD" "$CONFIG" "$OUT_DIR" "$@"
