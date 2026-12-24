#!/bin/sh
# SPDX-License-Identifier: MPL-2.0
#
# Copy runtime files into Docker Desktop. This is an internal step. Users
# should run install-radeon-cuda.ps1, which starts this script as root in the
# docker-desktop WSL distribution and registers the runtime afterwards.
#
# Usage: deploy-runtime.sh REPO [MODE] [ARCHIVE]
#   REPO      repository or package directory, as a path in that distribution
#   all       runtime, hook and AOTriton files from .local (default)
#   binary    only the runtime executable from .local
#   package   contents of ARCHIVE, a tar file made by prepare.py. The path is
#             absolute or relative to REPO
#
# Files go to /var/lib/docker/radeon-cuda. A replaced package is kept there
# as .package.*.previous. Docker is not restarted.
set -eu
# dockerd has its own file system view. /proc/PID/root gives access to it.
pid=$(pidof dockerd)
root=/proc/$pid/root/var/lib/docker/radeon-cuda
test -x "/proc/$pid/root/usr/bin/runc"
umask 022
mkdir -p "$root"
cd "$1"
if [ "${2:-}" = package ]; then
    # Unpack next to the old version, then swap directories.
    next=$(mktemp -d "$root/.package.XXXXXXXX")
    case "$3" in
        *.tar.gz) tar -xzf "$3" -C "$next" ;;
        *) tar -xf "$3" -C "$next" ;;
    esac
    chmod -R go-w,u-s,g-s "$next"
    chmod 755 "$next" "$next/runtime" "$next"/hook/bin/*
    cp "$next/runtime" "$root/runtime.next"
    if [ -e "$root/native" ]; then mv "$root/native" "$next.previous"; fi
    if ! mv "$next" "$root/native"; then
        if [ -d "$next.previous" ]; then mv "$next.previous" "$root/native"; fi
        exit 1
    fi
    mv "$root/runtime.next" "$root/runtime"
    exit
fi
# Rename the finished copy into place, so containers never see a partial file.
cp .local/oci-target/x86_64-unknown-linux-musl/release/radeon-cuda-runtime "$root/runtime.next"
chmod 755 "$root/runtime.next"
mv "$root/runtime.next" "$root/runtime"
if [ "${2:-}" = binary ]; then exit; fi
mkdir -p "$root/hook" "$root/aot/lib"
cp -R .local/hook/. "$root/hook/"
cp -R .local/aotriton/lib/. "$root/aot/lib/"
chmod -R go-w "$root/hook" "$root/aot"
