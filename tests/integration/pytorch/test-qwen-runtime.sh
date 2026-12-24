#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
cd "$(dirname "$0")/../../.."
precision=${1:-bf16}
case "$precision" in fp16|bf16) ;; *) exit 2;; esac
root=$(wslpath -w .)
docker.exe run --rm --runtime=radeon-cuda --network none \
    -e RCD_PROFILE=torch26 -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 \
    -e PYTHONPATH=/llm/packages -e BENCH="$precision-default" \
    -v "$root/.local/llm:/llm:ro" -v rcd-torch-cu124-cache:/rcdcache \
    -v "$root/tests/integration/pytorch/qbench.py:/qbench.py:ro" \
    pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime python -u /qbench.py qbench \
    2>&1 | tee ".local/oci-$precision.log"
grep -q 'QBENCH PASS default' ".local/oci-$precision.log"
