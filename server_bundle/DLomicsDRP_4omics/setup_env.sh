#!/usr/bin/env bash
# Create a conda env for the project.   bash setup_env.sh [cuda_tag]
#   cuda_tag: cu121 (default) | cu118 | cu124 | cpu   -> pick the one matching `nvidia-smi` driver
set -euo pipefail
cd "$(dirname "$0")"
CUDA=${1:-cu121}
ENV=${ENV_NAME:-dlomics}

if ! command -v conda >/dev/null; then
  echo "conda not found. Alternative: python3 -m venv .venv && source .venv/bin/activate, then run the pip lines below."
  exit 1
fi
eval "$(conda shell.bash hook)"
conda create -y -n "$ENV" python=3.10
conda activate "$ENV"

pip install --upgrade pip
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA}"
pip install -r requirements.txt
python code/check_env.py || true
echo "Activate with: conda activate $ENV"
