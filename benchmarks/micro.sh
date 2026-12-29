# SPDX-License-Identifier: MPL-2.0
set -e
cd /tmp
source /bench/env.sh
cp /bench/k.cu .
bash /bench/kernel.sh micro
