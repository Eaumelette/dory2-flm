#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Smoke-test the pinned FLM kernel toolchain by building the README example kernel.
set +u
export MLIR_AIE_DIR=/root/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=/root/flm-toolchain/peano/llvm-aie
REPO=${ROOT}/vendor/FastFlowLM
cd "$REPO" || exit 1
# shellcheck disable=SC1091
source flm-dev-kit/FLM_Xclbin/setup.sh > /tmp/kernel_setup.log 2>&1
echo "clang: $($PEANO_INSTALL_DIR/bin/clang++ --version | head -1)"
cd flm-dev-kit/FLM_Xclbin/Dequant_Q4_0_w128x512 || exit 1
make bitstream > /tmp/kernel_build.log 2>&1
echo "make_rc=$?"
tail -12 /tmp/kernel_build.log
find build -name '*.xclbin' 2>/dev/null | head -5
