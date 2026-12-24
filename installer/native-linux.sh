#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
#
# Register the runtime with a local Docker Engine on native Linux. This is an
# internal step. Users should run install-radeon-cuda.sh instead.
#
# Usage: native-linux.sh MODE BUNDLE [verified]
#   install   copy BUNDLE and register the runtime. Requires root
#   check     check the system and BUNDLE without changing anything
#   remove    remove the registration. Requires root. BUNDLE is not used
#   verified  with check: do not look for dependencies in BUNDLE, because
#             prepare.py checked the package and they may not be downloaded
#
# Requires systemd, Docker Engine on its standard socket, jq and
# /usr/bin/runc. BUNDLE is the directory made by prepare.py or a manually
# prepared one with the same layout (see runtime/README.md).
#
# Files changed:
#   /var/lib/docker/radeon-cuda/native   copied bundle
#   /etc/docker/daemon.json              runtime registration
#
# If Docker does not accept the change, the previous files and configuration
# are restored. After success they are kept as .native.*.previous and
# /etc/docker/.radeon-cuda.*.before and can be deleted manually.
# installer/test-native.py tests this script without Docker or a GPU.
set -euo pipefail
mode=$1
bundle=$2
root=/var/lib/docker/radeon-cuda
cfg=/etc/docker/daemon.json
fail() { echo "radeon-cuda: $*" >&2; exit 1; }
case $mode in install|check|remove) ;; *) fail 'Invalid mode';; esac
[[ $mode == check || $EUID == 0 ]] || fail 'Run installation or removal with sudo'
# ELF machine numbers used to check the bundle below.
case $(uname -sm) in
    'Linux x86_64') machine=62 ;;
    'Linux aarch64') machine=183 ;;
    *) fail 'Expected Linux x86_64 or aarch64' ;;
esac
for tool in docker dockerd jq systemctl; do command -v "$tool" >/dev/null || fail "Missing $tool"; done
# Always use the local engine, whatever context or DOCKER_HOST is set.
engine() { docker --host unix:///var/run/docker.sock "$@"; }
systemctl is-active --quiet docker.service || fail 'Expected active docker.service'
[[ $(engine info -f '{{.OSType}}') == linux && -x /usr/bin/runc ]] || fail 'Local Docker Engine and /usr/bin/runc required'
if [[ $mode != remove ]]; then
    [[ -c /dev/kfd ]] || fail 'Missing /dev/kfd. Check the amdgpu driver.'
    found=no
    for node in /sys/class/drm/renderD[0-9]*; do
        # 0x1002 is the PCI vendor ID of AMD.
        [[ -r $node/device/vendor && $(<"$node/device/vendor") == 0x1002 && -c /dev/dri/${node##*/} ]] || continue
        echo "Found AMD GPU /dev/dri/${node##*/}"
        found=yes
    done
    [[ $found == yes ]] || fail 'No AMD render node'
    for item in runtime hook/libcuda.so.1 hook/bin/rcd-het; do
        # Bytes 18-19 of an ELF header hold the machine number.
        [[ $(od -An -tu2 -j18 -N2 "$bundle/$item" | tr -d ' ') == "$machine" ]] || fail "Wrong architecture: $item"
    done
    if [[ $mode != check || ${3:-} != verified ]]; then
        for item in hook/register.so hook/version hook/bin/{cuobjdump,nvdisasm,ptxas} rcd/zluda/libnvcuda.so rcd/opt/rocm-7.2.1/lib/libamdhip64.so.7; do
            [[ -s $bundle/$item ]] || fail "Missing $bundle/$item"
        done
    fi
fi
exe=$root/native/runtime
read_config() { if [[ -e $cfg ]]; then cat "$cfg"; else echo '{}'; fi; }
# Do not take over a runtime with the same name from another product.
old=$(read_config | jq -er '(.runtimes["radeon-cuda"] // {"path":""}) | .path | strings')
[[ -z $old || $old == "$exe" ]] || fail 'Another runtime owns radeon-cuda'
if [[ $mode == check ]]; then echo 'Native Linux base prerequisites detected'; exit 0; fi
if [[ $mode == remove && -z $old ]]; then echo 'Already unregistered'; exit 0; fi
[[ ! -L $cfg ]] || fail 'Symlinked Docker configuration unsupported'

# Write and validate the new configuration before touching the active one.
umask 077
mkdir -p /etc/docker
tmp=$(mktemp /etc/docker/.radeon-cuda.XXXXXXXX)
trap 'rm -f -- "$tmp"' EXIT
if [[ $mode == remove ]]; then
    read_config | jq 'del(.runtimes["radeon-cuda"])' >"$tmp"
else
    read_config | jq --arg path "$exe" '.runtimes["radeon-cuda"] = {path:$path}' >"$tmp"
fi
dockerd --validate --config-file "$tmp"

# Copy to a new directory first, then swap it in. Keep the old one for rollback.
if [[ $mode == install ]]; then
    install -d -m 755 "$root"
    next=$(mktemp -d "$root/.native.XXXXXXXX")
    cp -a --no-preserve=ownership "$bundle/." "$next/"
    chmod -R go-w,u-s,g-s "$next"
    chmod 755 "$next" "$next/runtime" "$next"/hook/bin/{rcd-het,cuobjdump,nvdisasm,ptxas}
    if [[ -e $root/native ]]; then mv -T "$root/native" "$next.previous"; fi
    if ! mv -T "$next" "$root/native"; then
        if [[ -d $next.previous ]]; then mv -T "$next.previous" "$root/native"; fi
        fail 'Cannot stage runtime'
    fi
fi

# Activate the configuration and wait for Docker to report the change.
backup="$tmp.before"
if [[ -e $cfg ]]; then cp -p "$cfg" "$backup"; fi
mv -T "$tmp" "$cfg"
verify() {
    local registered
    registered=$(engine info -f '{{json .Runtimes}}' | jq -r 'has("radeon-cuda")') || return 1
    if [[ $mode == remove ]]; then [[ $registered == false ]]; else [[ $registered == true ]]; fi
}
if systemctl reload docker.service; then
    for attempt in {1..10}; do
        if verify; then echo "radeon-cuda $mode complete"; exit 0; fi
        sleep 1
    done
fi

# Docker did not accept the change. Restore the configuration and files.
if [[ -f $backup ]]; then mv -T "$backup" "$cfg"; else mv -T "$cfg" "$tmp"; fi
if [[ $mode == install ]]; then
    mv -T "$root/native" "$next"
    if [[ -d $next.previous ]]; then mv -T "$next.previous" "$root/native"; fi
fi
systemctl reload docker.service || echo 'Check Docker service manually' >&2
fail 'Registration failed. Restored previous configuration.'
