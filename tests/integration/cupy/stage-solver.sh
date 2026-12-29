#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Run in WSL from the repository root. Never install into the host loader path.
set -euo pipefail
stage=${1:-.local/suite}
mkdir -p "$stage/solver"
cd "$stage"
fetch() {
    local part=$1 digest=$2 file=${1##*/}
    if [[ ! -f "$file" ]]; then
        curl -fsSL --retry 2 "https://repo.radeon.com/rocm/apt/7.2.1/pool/main/$part" -o "$file.part"
        printf '%s  %s\n' "$digest" "$file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
    dpkg-deb -x "$file" solver
}
fetch h/hipsolver/hipsolver_3.2.0.70201-81~24.04_amd64.deb d3830c08b4329ea5f699bc0d76c6e6d7119b49e826de1da92e3b8960cc051887
fetch r/rocsolver/rocsolver_3.32.0.70201-81~24.04_amd64.deb d6b7769517d56cb17c90708356eece02d1e2b6aacb3dd1954561aed681993940
