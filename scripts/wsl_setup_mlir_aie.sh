#!/usr/bin/env bash
# One-time FLM kernel toolchain setup inside WSL (Ubuntu 24.04, root).
# Follows vendor/FastFlowLM/flm-dev-kit/FLM_Xclbin/README.md exactly.
set -euo pipefail
export TOOLS=/root/flm-toolchain
mkdir -p "$TOOLS" && cd "$TOOLS"
if [ ! -d mlir-aie ]; then
  git clone https://github.com/ngdxzy/mlir-aie.git
fi
cd "$TOOLS/mlir-aie"
git checkout 4143812c93bf205250a9b762fb09147410e87558
git submodule update --init --recursive
if [ ! -d ironenv ]; then
  python3.12 -m venv ironenv
fi
# shellcheck disable=SC1091
source ironenv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r python/requirements.txt
HOST_MLIR_PYTHON_PACKAGE_PREFIX=aie python3 -m pip install -r python/requirements_extras.txt
python3 -m pip install "mlir_aie==0.0.1.2025101504+ae29ec5" \
  -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-2
bash ./utils/build-mlir-aie-from-wheels.sh
test -f "$TOOLS/mlir-aie/install/bin/aiecc.py"
mkdir -p "$TOOLS/peano"
python3 -m pip install --no-deps --target "$TOOLS/peano" \
  "llvm-aie==22.0.0.2026090201+a36c62b9" \
  -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
test -f "$TOOLS/peano/llvm-aie/bin/clang++"
deactivate
echo SETUP_OK
df -h / | tail -1
