#!/usr/bin/env bash
set -e
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cp ${ROOT}/src/engine_cpp/dory2_cpu.cpp /root/dory2_cpu.cpp
cd /root
g++ -O3 -march=native -fopenmp -std=c++17 dory2_cpu.cpp -o dory2_cpu 2>&1 | head -30
ls -la /root/dory2_cpu
