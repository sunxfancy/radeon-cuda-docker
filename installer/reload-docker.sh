#!/bin/sh
# SPDX-License-Identifier: MPL-2.0
#
# Read or replace the configuration of the running Docker Desktop engine.
# This is an internal step. Users should run install-radeon-cuda.ps1, which
# starts this script as root in the docker-desktop WSL distribution.
#
# Usage:
#   reload-docker.sh read           print daemon.json as base64
#   reload-docker.sh apply SHA256   read a new daemon.json as base64 from
#                                   standard input, validate and activate it
#
# SHA256 is the hash of the configuration returned by read. If the file has
# changed since then, apply stops and leaves it alone. Base64 protects the
# text from encoding changes between Windows and Linux.
#
# The previous file is kept as rcd-before.json in the same directory,
# /run/config/docker. This changes only the running engine. The PowerShell
# installer and logon task use the desired setting in ~/.docker/daemon.json.
set -eu
# dockerd has its own file system view. /proc/PID/root gives access to it.
pid=$(pidof dockerd)
cd "/proc/$pid/root/run/config/docker"
if [ "$1" = read ]; then
    base64 daemon.json
    exit 0
fi
test "$1" = apply
umask 077
base64 -d >rcd-next.json
# Validate with the engine's own dockerd before replacing anything.
nsenter -t "$pid" -m -r -- /usr/bin/dockerd --validate --config-file /run/config/docker/rcd-next.json
test "$(sha256sum daemon.json | cut -d ' ' -f1)" = "$2"
cp -p daemon.json rcd-before.json
mv rcd-next.json daemon.json
# SIGHUP makes dockerd reload its configuration without stopping containers.
kill -HUP "$pid"
