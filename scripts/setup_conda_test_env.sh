#!/usr/bin/env bash
# Create/update the hls4ml-test conda env and install package + test dependencies.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${HLS4ML_CONDA_ENV:-hls4ml-test}"
eval "$(conda shell.bash hook)"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Updating existing conda env: ${ENV_NAME}"
  conda env update -f "${ROOT}/environment.yml" --prune
else
  echo "Creating conda env: ${ENV_NAME}"
  conda env create -f "${ROOT}/environment.yml"
fi
conda activate "${ENV_NAME}"
pip install -U pip setuptools wheel
pip install -e "${ROOT}[testing,testing-keras2]"
# TensorFlow 2.14 pins ml_dtypes==0.2.0; ONNX >=1.19 needs ml_dtypes>=0.5 (float4_e2m1fn).
pip install 'onnx>=1.4,<1.19'
# qkeras and a few profiling tests need these (not in [testing] extras alone).
pip install pyparsing matplotlib pandas seaborn
echo ""
echo "Done. Activate with:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "Run mxfp tests:"
echo "  cd ${ROOT} && pytest test/pytest/test_types.py -k mxfp -q"
echo "  cd ${ROOT} && pytest test/pytest/test_mxfp_config.py -q"