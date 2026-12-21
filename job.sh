#!/bin/sh

# job.sh - Executed by HTCondor to run an experiment

source ./.env
[ -n "$DATA_CACHE" ] && mkdir -p "$DATA_CACHE"

if [ -n "$WANDB_API_KEY" ]; then
    echo "Logging in to WandB..."
    uvx wandb login "$WANDB_API_KEY"
fi

echo ""
echo "=== Starting Experiment ==="
uv run driver.py $@
