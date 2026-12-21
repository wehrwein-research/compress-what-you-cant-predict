#!/bin/sh
# Build openh264 (if needed) and run a single method evaluation.
#
# Usage:
#   ./evaluation/run_eval.sh <method> [args...]
#
# Methods: baseline_h264, genframe_h264, residual_h264, genresid_h264,
#          vvc, residual_vvc, dcvc
#
# Examples:
#   ./evaluation/run_eval.sh baseline_h264 --dataset bridge_52wks --split test_dispersed \
#       --fps 1.0 --sweep_qp 22 26 30 34 38 42
#   ./evaluation/run_eval.sh genframe_h264 --dataset /path/to/bridge_52wks --split test_dispersed \
#       --fps 1.0 -a run_name:latest --sweep_qp 22 26 30 34 38 42 -o results/genframe_h264.json
#   ./evaluation/run_eval.sh vvc --dataset rane_52wks --split test_after \
#       --sweep_qp 22 27 32 37 42
#   ./evaluation/run_eval.sh dcvc --dataset rane_52wks --split test_after \
#       --dcvc-dir path/to/DCVC-FM --q-indexes 10 25 40 55 --float16 --workers 8

set -e

METHOD="$1"
shift

source ./.env 2>/dev/null || true
[ -n "$DATA_CACHE" ] && mkdir -p "$DATA_CACHE"
uvx wandb login "$WANDB_API_KEY" 2>/dev/null || true

# Unbuffered stdout so per-clip progress lands in condor out.txt in real time (vvc output bug)
export PYTHONUNBUFFERED=1

# FFmpeg shared libraries — always needed since FFmpeg links against both
# Set FFMPEG_LIB_DIRS in .env to the lib dirs of your libvvenc and libvmaf installs
export LD_LIBRARY_PATH="${FFMPEG_LIB_DIRS:+${FFMPEG_LIB_DIRS}:}${LD_LIBRARY_PATH}"

# Clone, patch, and build openh264 if needed (H.264-based methods only)
case "$METHOD" in
    baseline_h264|genframe_h264|residual_h264|genresid_h264)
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
        ;;
esac

if [ ! -f vvenc/libvvenc.so ]; then
    git submodule update --init vvenc
    cd vvenc
    make shared
    cd ..
    echo "vvenc built."
fi

if [ ! -f vvdec/libvvdec.so ]; then
    git submodule update --init vvdec
    cd vvdec
    make shared
    cd ..
    echo "vvdec built."
fi

echo "=== Running ${METHOD} evaluation ==="
echo "Args: $@"
echo ""

uv run python "evaluation/${METHOD}.py" "$@"
