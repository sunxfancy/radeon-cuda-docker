#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
cd /rcd
[[ -z "$(ls -A)" ]] || { echo 'Expected an empty volume' >&2; exit 1; }
for name in dx comgr hip-runtime-amd hsa-rocr rocprofiler-register rocm-core; do
  dpkg-deb -x "/packages/$name.deb" .
done
tar xzf /packages/z.tar.gz --no-same-owner
mkdir noble deps
for lib in ld-linux-x86-64.so.2 libc.so.6 libdl.so.2 libgcc_s.so.1 libm.so.6 libpthread.so.0 librt.so.1 libstdc++.so.6 libz.so.1 libzstd.so.1; do
  cp -L "/usr/lib/x86_64-linux-gnu/$lib" noble/
done
cp /packages/lib{drm.so.2,drm_amdgpu.so.1,elf.so.1,numa.so.1} deps/
cp /examples/store_tid.{ptx,cubin,sass} .
install -m 755 /packages/{probe,runtime} .
