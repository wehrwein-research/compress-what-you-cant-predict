#!/bin/sh
set -e

WORLD_SIZE=$1
SHARD=$2
CONFIG=$3
shift 3

echo "=== Train Preprocessing ==="
echo "Shard: $SHARD / $WORLD_SIZE"
echo "Config: $CONFIG"
echo ""

.venv/bin/python -u preprocessing/train_prepro.py "$WORLD_SIZE" "$SHARD" "$CONFIG" "$@"
