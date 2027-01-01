#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Build the pinned Linux provider. Keep the upstream target layout for check.py.
set -euo pipefail
cd "$(dirname "$0")/.."
feature=${1:?expected cdna or cdna-mfma}
case "$feature" in cdna|cdna-mfma) ;; *) exit 2 ;; esac
[[ $(uname -sm) == "Linux x86_64" ]] || { echo 'CDNA builds require x86-64 Linux' >&2; exit 1; }
pin=$(python3 -c 'import json; print(json.load(open("hook/tools/zluda_routes.json"))["revision"])')
cd vendor/ZLUDA
if [[ ! -e .git || ! -f Cargo.toml ]]; then
    echo 'Run git submodule update --init --recursive vendor/ZLUDA first' >&2
    exit 1
fi
# Windows worktrees have drive-letter gitdir pointers that Linux Git cannot read.
head=$(git rev-parse HEAD 2>/dev/null || git.exe rev-parse HEAD)
[[ ${head%$'\r'} == "$pin" ]] || { echo "Expected ZLUDA $pin" >&2; exit 1; }
if grep -q $'\r$' ptx/lib/cdna.sh; then
    echo 'ZLUDA requires LF line endings. Initialize the submodule with core.autocrlf=false.' >&2
    exit 1
fi
opts=()
[[ ${2:-no} != yes ]] || opts+=(--offline)
export CARGO_TARGET_DIR="$PWD/target"
# ZLUDA keys its JIT cache by revision. Separate the two feature sets.
export VERGEN_GIT_SHA="$pin-$feature"
cargo build --locked --release "${opts[@]}" -p zluda -p compiler --features "ptx/$feature"
if [[ ${3:-no} == yes ]]; then
    checks=()
    if [[ $feature == cdna-mfma ]]; then
        checks+=(--mfma)
        clang++ -std=c++20 -O2 -pthread tests/cdna/mfma.cpp -o target/mfma-test
        target/mfma-test
    fi
    python3 -B tests/cdna/check_fp8.py .
    python3 -B tests/cdna/check.py . "${checks[@]}"
fi
