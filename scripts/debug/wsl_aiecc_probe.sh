#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
set +u
export MLIR_AIE_DIR=/root/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=/root/flm-toolchain/peano/llvm-aie
cd ${ROOT}/vendor/FastFlowLM || exit 1
source flm-dev-kit/FLM_Xclbin/setup.sh > /dev/null 2>&1
cd flm-dev-kit/FLM_Xclbin/Dequant_Q4_0_w128x512/build/bitstream/from_iron || exit 1
ls -la
aiecc.py --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge --aie-generate-xclbin --xclbin-name=dequant.xclbin ../../mlir/dequant.mlir > /tmp/aiecc_probe.log 2>&1
echo "rc=$?"
tail -25 /tmp/aiecc_probe.log
ls -la
