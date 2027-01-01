#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
#
# Build the Rust programs (runtime and lift) and the C/C++ hook, then
# optionally test and package them. Run with --help for options and examples.
# From PowerShell use tools/build.ps1. Setup is described in docs/packages.md.
#
# Order of work for each CPU:
#   cargo build        static musl binaries in build/rcd/rust
#   tools/assemble.py  hook build and payload in build/rcd/CPU/PROFILE
# With --package, tools/package.sh then creates the archives in dist/.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash tools/build.sh [options]

Build the runtime, lifter and hook on Linux or WSL2. Without options this
makes a debug build for the current CPU.

Options:
  --arch CPU      x86_64. Default: current CPU
  --release       build with optimizations
  --cdna          build ZLUDA for gfx942 and gfx950 alongside RDNA
  --cdna-mfma     same, with experimental native matrix instructions
  --test          run the Python, Rust and hook tests. Hook tests are
                  skipped when building for a different CPU
  --package       create archives in dist/, bundling x86_64 runtime dependencies. Implies --release
  --offline       use only dependencies that are already cached
  --bundle-deps   create an x86_64 package that contains the third-party
                  archives. Implies --package.
  --clean         delete build/rcd first. On its own it only cleans. The
                  download cache in build/pack-cache is kept
  -h, --help      show this help

Environment variables:
  RCD_JOBS            parallel hook compile jobs (default 4)
  RCD_CC, RCD_CXX     cross compilers for the other CPU
  RCD_SYSROOT         sysroot for the cross compiler

Requires cargo with the musl targets, cmake, clang, python3, curl and
dpkg-deb. See docs/packages.md for the install commands.

Examples:
  bash tools/build.sh --test
  bash tools/build.sh --arch x86_64 --package --test
  bash tools/build.sh --arch x86_64 --bundle-deps
EOF
}

cd "$(dirname "$0")/.."
arch=$(uname -m)
profile=debug
package=no
test=no
offline=no
clean=no
mode=online
provider=()
while (($#)); do
    case $1 in
        --arch) arch=${2:?expected x86_64}; shift ;;
        --release) profile=release ;;
        --cdna|--cdna-mfma)
            (("${#provider[@]}" == 0)) || { echo 'Choose one CDNA mode' >&2; exit 2; }
            provider=("${1#--}") ;;
        --test) test=yes ;;
        --package) package=yes; profile=release ;;
        --offline) offline=yes ;;
        --bundle-deps) mode=offline; package=yes; profile=release ;;
        --clean) clean=yes ;;
        -h|--help) usage; exit ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ $(uname -s) == Linux ]] || { echo 'Run under Linux or WSL2'; exit 1; }
if [[ $clean == yes ]]; then
    # Never delete through a symbolic link.
    [[ ! -L build && ! -L build/rcd ]] || exit 1
    rm -rf -- build/rcd
    if [[ $test == no && $package == no && $profile == debug && ${#provider[@]} == 0 ]]; then exit; fi
fi
case $arch in
    all|x86_64) targets=(x86_64) ;;
    *) echo 'Invalid architecture' >&2; exit 2 ;;
esac
# In WSL, fall back to the Windows Cargo if Linux Cargo is not installed.
cargo=cargo
if ! command -v cargo >/dev/null && command -v cargo.exe >/dev/null; then cargo=cargo.exe; fi
for tool in "$cargo" cmake clang python3 curl dpkg-deb; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
export PYTHONDONTWRITEBYTECODE=1
opts=(--locked --target-dir build/rcd/rust)
[[ $offline == no ]] || opts+=(--offline)
if [[ $test == yes ]]; then
    python3 -m unittest discover
    for crate in runtime lift; do "$cargo" test "${opts[@]}" --manifest-path "$crate/Cargo.toml"; done
fi
if ((${#provider[@]})); then
    bash tools/build-zluda.sh "${provider[0]}" "$offline" "$test"
fi
flags=()
[[ $profile == debug ]] || flags+=(--release)
# rust-lld ships with Rust, so linking needs no musl toolchain.
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
if [[ $cargo == cargo.exe ]]; then
    # WSL passes only the variables named in WSLENV to Windows programs.
    export WSLENV="CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER:${WSLENV:-}"
fi
for cpu in "${targets[@]}"; do
    for crate in runtime lift; do
        features=()
        [[ $crate != runtime ]] || features=(--features bundled)
        "$cargo" build "${features[@]}" "${opts[@]}" "${flags[@]}" --manifest-path "$crate/Cargo.toml" --target "$cpu-unknown-linux-musl"
    done
    python3 tools/assemble.py "$cpu" "$profile" "$test" "$offline" "${provider[@]}"
done
if [[ $package == yes ]]; then
    RCD_OFFLINE=$offline bash tools/package.sh "$mode" "${targets[@]}"
fi
