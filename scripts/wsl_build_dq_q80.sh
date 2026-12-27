#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
set +u
export MLIR_AIE_DIR=/root/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=/root/flm-toolchain/peano/llvm-aie
REPO=${ROOT}/vendor/FastFlowLM
cd "$REPO" || exit 1
bash ${ROOT}/scripts/wsl_fix_crlf.sh > /dev/null 2>&1
source flm-dev-kit/FLM_Xclbin/setup.sh > /tmp/setup_q8.log 2>&1
cd flm-dev-kit/FLM_Xclbin/Dequant_Q8_0_w128x512 || exit 1
make bitstream > /tmp/build_q8.log 2>&1
echo "rc=$?"
tail -6 /tmp/build_q8.log
find build -name '*.xclbin' 2>/dev/null
