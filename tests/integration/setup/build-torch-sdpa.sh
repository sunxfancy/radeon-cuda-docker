#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar -C "$tmp" -xf .local/torch-headers.tar
cmake -S hook -B build/hook-torch -DRCD_BUILD_DRIVER=OFF -DRCD_TORCH_INCLUDE="$tmp/include"
cmake --build build/hook-torch --target torch_router --parallel 2
cp build/hook-torch/lib/torch-router.so .local/torch-router-next.so
mv .local/torch-router-next.so .local/hook/torch-router.so
