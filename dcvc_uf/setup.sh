#!/bin/bash
# Build the DCVC-UF environment. Run inside a GPU job (see submit.sh), never on
# the head node. Idempotent: re-running skips steps that already completed.
#
# The inference extension (CUTLASS kernels for real bitstream coding) is built
# for the GPU the job lands on, so it lives in a per-arch venv:
#   $UF_DIR/.venv-sm75   (2080 Ti — training)
#   $UF_DIR/.venv-sm90   (H100 — evaluation)
#
# Usage: ./dcvc_uf/submit.sh setup [--h100]

set -e
. ./dcvc_uf/env.sh

if [ ! -d "$UF_DIR/DCVC/.git" ]; then
    git clone https://github.com/microsoft/DCVC "$UF_DIR/DCVC"
    git -C "$UF_DIR/DCVC" checkout "$UF_COMMIT"
fi
# YUV-weighted PSNR for PNG input (matching the DCVC-FM / VVC baselines) and
# non-negative MS-SSIM; re-applied from scratch so patch updates take effect
git -C "$UF_DIR/DCVC" checkout -- test_video.py src/utils/metrics.py
git -C "$UF_DIR/DCVC" apply "$PWD/dcvc_uf/uf_yuv_psnr.patch"
if [ ! -d "$UF_DIR/DCVC/third_party/cutlass/.git" ]; then
    git clone --depth 1 --branch v4.4.1 https://github.com/NVIDIA/cutlass "$UF_DIR/DCVC/third_party/cutlass"
fi

if [ ! -x "$UF_VENV/bin/python" ]; then
    uv venv --python 3.12 "$UF_VENV"
fi
export VIRTUAL_ENV="$UF_VENV"
if ! "$UF_PY" -c 'import torch' 2>/dev/null; then
    uv pip install torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu130
    uv pip install -r "$UF_DIR/DCVC/requirements.txt" setuptools wheel
fi

if ! "$UF_PY" -c 'import MLCodec_extensions_cpp' 2>/dev/null; then
    (cd "$UF_DIR/DCVC/src/cpp" && uv pip install --no-build-isolation .)
fi

# Kernels are tuned for sm80+; if the build fails on a 2080 Ti that only blocks
# bitstream evaluation there (training is pure PyTorch).
if ! "$UF_PY" -c 'import inference_extensions_cuda' 2>/dev/null; then
    (cd "$UF_DIR/DCVC/src/layers/extensions/inference" && uv pip install --no-build-isolation .) \
        || echo ">>> inference_extensions_cuda failed to build on sm$UF_SM"
fi

"$UF_VENV/bin/python" - << EOF
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))
import MLCodec_extensions_cpp  # noqa: F401
print('MLCodec_extensions_cpp ok')
try:
    import inference_extensions_cuda  # noqa: F401
    print('inference_extensions_cuda ok')
except ImportError as e:
    print('inference_extensions_cuda unavailable:', e)
EOF
