# SPDX-License-Identifier: MPL-2.0
set -e
source /bench/env.sh
if compgen -G "/seed/*.entry" >/dev/null; then cp -n /seed/*.entry /rcdcache/; fi
if [[ $1 == qwen ]]; then export LD_LIBRARY_PATH=/newdrv/sm90:$LD_LIBRARY_PATH; fi
ln -s /aot/lib/libaotriton_v2.so.0.15.0 /tmp/libaotriton_v2.so.0
export LD_LIBRARY_PATH=/tmp:/aot/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/tmp:/model/packages
timeout 600 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /newdrv/register.so:/newdrv/libcublas.so.12 "$(which python)" -u /bench/ops.py "$@"
