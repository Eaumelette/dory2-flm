#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Normalize LF line endings for build scripts under flm-dev-kit (Windows clone had CRLF).
set -u
cd ${ROOT}/vendor/FastFlowLM/flm-dev-kit || exit 1
find FLM_Xclbin FLM_DLL -type f \( -name '*.sh' -o -name '*.mk' -o -name 'Makefile' -o -name '*.py' -o -name '*.cmake' \) -print0 \
  | xargs -0 sed -i 's/\r$//'
file FLM_Xclbin/setup.sh | cut -c1-140
