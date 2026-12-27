#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Runs the FLM kernel toolchain setup with logging inside WSL.
bash ${ROOT}/scripts/wsl_setup_mlir_aie.sh > /root/flm_toolchain_setup.log 2>&1
rc=$?
echo "setup_rc=$rc"
tail -8 /root/flm_toolchain_setup.log
