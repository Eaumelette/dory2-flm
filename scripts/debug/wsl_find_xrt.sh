#!/usr/bin/env bash
curl -sL --max-time 30 http://deb.debian.org/debian/pool/main/x/xrt/ | grep -oE 'href="libxrt[^"]+"' | tail -20
