#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
#
# Create release archives in dist/ from an existing release build. This
# only starts tools/package.py from the repository root. The usual way to
# build and package in one step is: bash tools/build.sh --package
#
# Usage:
#   bash tools/package.sh online x86_64 [aarch64]
#   bash tools/package.sh offline x86_64
#   bash tools/package.sh --help
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -B tools/package.py "$@"
