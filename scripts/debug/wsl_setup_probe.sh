#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export MLIR_AIE_DIR=/root/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=/root/flm-toolchain/peano/llvm-aie
cd ${ROOT}/vendor/FastFlowLM || exit 1
set +u
bash -x flm-dev-kit/FLM_Xclbin/setup.sh > /tmp/probe.out 2>&1
echo "rc=$?"
tail -25 /tmp/probe.out
