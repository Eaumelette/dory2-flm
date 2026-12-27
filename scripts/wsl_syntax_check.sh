#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
set +u
R=${ROOT}/vendor/FastFlowLM
cd "$R/src" || exit 1
g++-13 -std=c++20 -fsyntax-only -fopenmp \
  -Iinclude -I../flm-dev-kit/FLM_DLL/include -Icommon -I. -I/root/xrtroot/include -I/root/xrtroot/include/xrt \
  common/AutoModel/modeling_dory2.cpp 2>&1 | head -25
echo "modeling_dory2 rc=${PIPESTATUS[0]}"
g++-13 -std=c++20 -fsyntax-only -fopenmp \
  -Iinclude -I../flm-dev-kit/FLM_DLL/include -Icommon -I. -I/root/xrtroot/include -I/root/xrtroot/include/xrt \
  common/AutoModel/builtin_frontends.cpp 2>&1 | head -15
echo "builtin_frontends rc=${PIPESTATUS[0]}"
g++-13 -std=c++20 -fsyntax-only -fopenmp \
  -Iinclude -I../flm-dev-kit/FLM_DLL/include -Icommon -I. -I/root/xrtroot/include -I/root/xrtroot/include/xrt \
  common/AutoModel/builtin_backends.cpp 2>&1 | head -15
echo "builtin_backends rc=${PIPESTATUS[0]}"
