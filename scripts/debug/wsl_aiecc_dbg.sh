#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
set +u
export MLIR_AIE_DIR=/root/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=/root/flm-toolchain/peano/llvm-aie
cd ${ROOT}/vendor/FastFlowLM || exit 1
source flm-dev-kit/FLM_Xclbin/setup.sh > /dev/null 2>&1
A=$(which aiecc.py); echo "aiecc=$A"
head -25 "$A"
echo "=== help"
aiecc.py --help 2>&1 | grep -iE 'xclbin|verbose|debug' | head -10
echo "=== run with PYTHONPATH kept"
cd flm-dev-kit/FLM_Xclbin/Dequant_Q4_0_w128x512/build/bitstream/from_iron || exit 1
python3 "$A" -v --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge --aie-generate-xclbin --xclbin-name=dequant.xclbin ../../mlir/dequant.mlir > /tmp/aiecc2.log 2>&1
echo "rc=$?"
wc -c /tmp/aiecc2.log
tail -20 /tmp/aiecc2.log
ls *.xclbin 2>&1
