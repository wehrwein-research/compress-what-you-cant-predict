#!/bin/sh
# Build openh264 (if needed) and run a VIRAT evaluation.
#
# Usage:
#   ./evaluation/run_eval_virat.sh <method> [args...]
#
# Examples:
#   ./evaluation/run_eval_virat.sh baseline_h264 --dataset /path/to/virat --virat \
#       --split all --limit_frames 600 --sweep_qp 36 38 40 42 -o results/bl.json
#   ./evaluation/run_eval_virat.sh genframe_h264 --dataset /path/to/virat --virat -a artifact \
#       --split all --limit_frames 600 --sweep_qp 36 38 40 42 -o results/gf.json

set -e

METHOD="$1"
shift

source ./.env 2>/dev/null || true
uvx wandb login "$WANDB_API_KEY" 2>/dev/null || true

# Clone, patch, and build openh264 if needed
if [ ! -f openh264/libopenh264.so ]; then
    if [ ! -d openh264/.git ]; then
        git clone --depth 1 --branch v2.6.0 https://github.com/cisco/openh264 openh264
    fi
    cd openh264
    git apply ../evaluation/openh264-external-iframe.patch
    make -j$(nproc) libraries
    cd ..
    echo "openh264 built."
fi

if [ ! - f vvenc/libvvenc.so ]; then
    if [ ! -d vvenc/.git ]; then
        git submodule update --init
    else
        git submodule update --init
    fi
    cd vvenc
    make shared
    cd ..
    echo "vvenc built."
fi

if [ ! - f vvdec/libvvdec.so ]; then
    if [ ! -d vvdec/.git ]; then
        git submodule update --init
    else
        git submodule update --init
    fi
    cd vvdec
    make shared
    cd ..
    echo "vvdec built."
fi

echo "=== Running ${METHOD} VIRAT evaluation ==="
echo "Args: $@"
echo ""

uv run python "evaluation/${METHOD}.py" "$@"
