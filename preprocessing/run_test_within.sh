#!/bin/sh
set -e

CONFIG=$1

echo "=== Test Within Preprocessing ==="
echo "Config: $CONFIG"
echo ""

.venv/bin/python -u preprocessing/test_within_prepro.py "$CONFIG"
