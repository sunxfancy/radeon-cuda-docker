# SPDX-License-Identifier: MPL-2.0
param([Parameter(Mandatory)][string]$ProviderDir, [string]$RuntimeVolume="rcd-wsl-721-zluda-caa2cea")
$dir=(Resolve-Path $ProviderDir).Path
$src=(Resolve-Path "$PSScriptRoot/context_teardown.c").Path
$cmd='gcc -I/usr/local/cuda/include /probe.c -L/provider -lnvcuda -Wl,--allow-shlib-undefined -o /tmp/check
exec /rcd/noble/ld-linux-x86-64.so.2 --library-path /provider:/rcd/noble:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps /tmp/check'
docker run --pull never --network none --rm --device /dev/dxg -e HSA_ENABLE_DXG_DETECTION=1 -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v "${RuntimeVolume}:/rcd:ro" -v "${dir}:/provider:ro" -v "${src}:/probe.c:ro" --entrypoint bash nvcr.io/nvidia/tritonserver:24.12-py3 -ec ($cmd.Replace("`r",''))
exit $LASTEXITCODE
