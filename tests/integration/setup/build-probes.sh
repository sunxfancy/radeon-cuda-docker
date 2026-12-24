#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
out=.local/runtime-721
mkdir -p "$out"
for probe in probe runtime; do
  gcc -std=gnu11 -O2 "tests/integration/cuda/$probe.c" -ldl -o "$out/$probe"
done
for lib in libdrm.so.2 libdrm_amdgpu.so.1 libelf.so.1 libnuma.so.1; do
  cp -L "/usr/lib/x86_64-linux-gnu/$lib" "$out/$lib"
done
