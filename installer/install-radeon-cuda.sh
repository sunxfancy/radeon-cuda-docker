#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
#
# Install the radeon-cuda Docker runtime from Linux or WSL2. Run with --help
# for options and examples. This script only selects the right installer:
#
#   WSL2                     install-radeon-cuda.ps1, through PowerShell 7
#   Linux, extracted package prepare.py, then native-linux.sh
#   Linux, --bundle or source checkout      native-linux.sh
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
usage() {
    cat <<'EOF'
Usage: bash installer/install-radeon-cuda.sh [options]

Install the radeon-cuda runtime, so that containers can use the AMD GPU with
docker run --runtime=radeon-cuda. Docker's default runtime is not changed.
Without options this installs. On native Linux, use sudo to install or
uninstall.

Options:
  --on-demand         install the per-user component launcher without sudo
  --check             check the requirements without changing anything
  --uninstall         remove the runtime from the Docker configuration.
                      Copied files and caches are kept
  --deps-dir DIR      trusted Linux dependencies for a package
  --bundle DIRECTORY  native Linux only: install this prepared directory
                      Default in a source checkout: .local/linux-bundle
  -BinaryOnly         WSL2 source checkout only: update only the runtime
                      executable
  -h, --help          show this help

Native Linux requires Docker Engine running as root under systemd, jq,
/usr/bin/runc, /dev/kfd and an AMD render node. It has not been tested on a
real GPU. WSL2 requires Docker Desktop and PowerShell 7 on Windows.

Only install files you trust. Containers that use this runtime get access to
the GPU. See docs/packages.md for packages and runtime/README.md for bundles.

Examples:
  bash installer/install-radeon-cuda.sh --check
  sudo bash installer/install-radeon-cuda.sh
  sudo bash installer/install-radeon-cuda.sh --bundle /path/to/linux-bundle
  sudo bash installer/install-radeon-cuda.sh --uninstall
EOF
}
fail() { echo "radeon-cuda: $*" >&2; exit 1; }
if [[ ${1:-} == --on-demand ]]; then
    (($# == 1)) || fail 'Use --on-demand alone'
    if grep -qi microsoft /proc/sys/kernel/osrelease; then
        exec pwsh.exe -NoProfile -File "$(wslpath -w "$dir/install-radeon-cuda.ps1")" -OnDemand
    fi
    exec python3 -B "$dir/install_components.py"
fi
[[ ! -f "$dir/../core/platform" || ${1:-} == --help ]] || fail 'Use --on-demand with the core ZIP'
mode=install
bundle="$dir/../.local/linux-bundle"
custom=no
deps=()
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        -BinaryOnly) [[ $mode == install ]] || fail 'Choose one mode'; mode=binary ;;
        --check|-Check) [[ $mode == install ]] || fail 'Choose one mode'; mode=check ;;
        --uninstall|-Uninstall|-Unregister) [[ $mode == install ]] || fail 'Choose one mode'; mode=remove ;;
        --deps-dir) (($# >= 2)) || fail 'Missing dependency directory'; deps=(--deps-dir "$2"); shift ;;
        --bundle) (($# >= 2)) || fail 'Missing bundle directory'; bundle=$2; custom=yes; shift ;;
        *) fail "Unknown argument: $1" ;;
    esac
    shift
done
# WSL2: Docker Desktop is managed from Windows, so continue in PowerShell.
if grep -qi microsoft /proc/sys/kernel/osrelease; then
    [[ $custom == no ]] || fail '--bundle is for native Linux'
    command -v pwsh.exe >/dev/null || fail 'Install PowerShell 7 on Windows'
    args=()
    case $mode in binary) args=(-BinaryOnly);; check) args=(-Check);; remove) args=(-Unregister);; esac
    if ((${#deps[@]})); then args+=(-DepsDir "${deps[1]}"); fi
    exec pwsh.exe -NoProfile -File "$(wslpath -w "$dir/install-radeon-cuda.ps1")" "${args[@]}"
fi
[[ $mode != binary ]] || fail '-BinaryOnly requires Docker Desktop'
# Extracted package: verify it and prepare the files in a temporary directory.
if [[ -f $dir/../package.json && $custom == no && $mode != remove ]]; then
    if [[ $mode == check ]]; then
        python3 -B "$dir/prepare.py" linux --check "${deps[@]}"
        # Online dependencies are not downloaded yet, so skip that part of the check.
        exec bash "$dir/native-linux.sh" check "$dir/../payload" verified
    fi
    [[ $EUID == 0 ]] || fail 'Run installation with sudo'
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    python3 -B "$dir/prepare.py" linux --output "$tmp/native" "${deps[@]}"
    bash "$dir/native-linux.sh" install "$tmp/native"
    exit
fi
((${#deps[@]} == 0)) || fail "--deps-dir requires an installation package"
# Prepared bundle, or removal, which needs no package files.
exec bash "$dir/native-linux.sh" "$mode" "$bundle"
