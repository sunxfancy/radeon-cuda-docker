#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Only inside a fresh CUDA 12.8 devel container. No installed hook or cache.
set -euo pipefail
cd "$(mktemp -d)"
mkdir /hook /rcdcache
mkdir /hook/bin
echo hopper-gpu-test >/hook/version
ln -s /usr/local/cuda/bin/{ptxas,cuobjdump,nvdisasm} /hook/bin/
ln -s "$(command -v rcd-het)" /hook/bin/
# Exercise the production module loader without interposing unrelated APIs.
echo '{ global: cuModuleLoad; cuTensorMapEncodeTiled; local: *; };' >exports
gcc -shared -fPIC -ffunction-sections -Wl,--gc-sections,--version-script=exports \
    -O2 -Wall -Wextra -Werror -I/src/hook/include -I/usr/local/cuda/include /src/hook/src/driver/{module,tensor_map}.c -ldl -o shim.so
