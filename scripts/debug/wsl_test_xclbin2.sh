#!/usr/bin/env bash
B=/root/xrt225/root/usr/bin/xclbinutil
L=/root/xrt225/root/usr/lib/x86_64-linux-gnu
file "$B"
LD_LIBRARY_PATH="$L" "$B" --version 2>&1 | head -3
echo "--- ldd"
LD_LIBRARY_PATH="$L" ldd "$B" 2>&1 | grep -iE 'not found|xrt' | head -8
