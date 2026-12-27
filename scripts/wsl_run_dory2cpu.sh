#!/usr/bin/env bash
ROOT="${DORY2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
/root/dory2_cpu ${ROOT}/out/dory2-bf16/model.q4nx 1784,8961,1307,5498,1395 -k 4 -top 8 -layers
echo "rc=$?"
