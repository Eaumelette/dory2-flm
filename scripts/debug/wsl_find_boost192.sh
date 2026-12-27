#!/usr/bin/env bash
curl -sL --max-time 30 http://deb.debian.org/debian/pool/main/b/boost1.92/ | grep -oE 'href="libboost-(filesystem|program-options)[0-9.]*[^"]*_amd64\.deb"' | tail -10
