#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
#
# Build the hook and run its CPU tests, as the Linux CI job does. Use this
# after changing hook/ and before opening a pull request.
#
# On Linux or in WSL, from any directory:
#   bash tools/check-linux.sh
#
# Install a C/C++ compiler, CMake 3.20+, Clang, Python 3 and binutils first.
# The CUDA header is expected in .local/headers. From the repository root:
#   python3 -m pip install --target .local/headers --only-binary=:all: \
#     --no-deps nvidia-cuda-runtime-cu12==12.8.90 nvidia-cuda-nvcc-cu12==12.9.86
#
# No GPU, Docker or ROCm is needed. Output goes to build/hook-ci. The script
# stops at the first failure with a nonzero status.
set -euo pipefail
cd "$(dirname "$0")/.."
# Check shell syntax without running the scripts.
bash -n tests/integration/setup/build-probes.sh
bash -n tests/integration/setup/stage-runtime.sh
# Build the default targets and two optional driver variants, then run CTest.
cmake -S hook -B build/hook-ci -DRCD_TESTS=ON
cmake --build build/hook-ci --parallel 4 --target all deferred sm90
ctest --test-dir build/hook-ci --output-on-failure
# Generated code must stay in the build directory, not in the source tree.
test ! -e hook/generated_streams.inc
test -s build/hook-ci/generated/generated_streams.inc
