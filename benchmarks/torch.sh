# SPDX-License-Identifier: MPL-2.0
set -e
source /bench/env.sh
timeout 300 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /newdrv/register.so:/newdrv/libcublas.so.12 "$(which python)" -u /bench/ops.py "$@"
