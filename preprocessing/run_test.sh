#!/bin/sh
set -e

CONFIG=$1

echo "=== Test Preprocessing ==="
echo "Config: $CONFIG"
echo ""

.venv/bin/python -u preprocessing/test_prepro.py 1 0 "$CONFIG"
