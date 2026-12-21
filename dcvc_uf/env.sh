# Sourced by every dcvc_uf job script. Paths for the DCVC-UF experiment.

source ./.env

export UF_DIR=${UF_DIR:-path/to/DCVC-UF}
export UF_COMMIT=cbdae87
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
# keep uv-managed python next to the DCVC-UF checkout
export UV_PYTHON_INSTALL_DIR="$UF_DIR/python"
export PYTHONUNBUFFERED=1

UF_SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
export UF_SM
export UF_VENV="$UF_DIR/.venv-sm$UF_SM"
export UF_PY="$UF_VENV/bin/python"
