# SPDX-License-Identifier: MPL-2.0
param(
    [Parameter(Mandatory)][string]$HookDir,
    [Parameter(Mandatory)][string]$DriverDir,
    [Parameter(Mandatory)][string]$Sm90Dir,
    [Parameter(Mandatory)][string]$Packages,
    [Parameter(Mandatory)][string]$Texture
)
$ErrorActionPreference = 'Stop'
$hook = (Resolve-Path -LiteralPath $HookDir).Path
$driver = (Resolve-Path -LiteralPath $DriverDir).Path
$sm90 = (Resolve-Path -LiteralPath $Sm90Dir).Path
$pkg = (Resolve-Path -LiteralPath $Packages).Path
$tex = (Resolve-Path -LiteralPath $Texture).Path
$cmd = 'export PYTHONPATH=/pkg/lib/python3.12/site-packages:/pkg:$PYTHONPATH
export LD_LIBRARY_PATH=/sm90:/driver:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:/pkg/lib:/pkg/astra:$(echo /usr/local/lib/python3.12/dist-packages/nvidia/*/lib|tr " " ":"):$LD_LIBRARY_PATH
exec timeout -k 4 130 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /texture.so:/driver/register.so:/driver/libcublas.so.12:libcudart.so.12 "$(command -v python3)" -u /apps.py "$APP"'
foreach ($app in 'sift','astra') {
    $defer = [int]($app -eq 'sift')
    docker run --pull never --rm --network none --device /dev/dxg --tmpfs /rcdcache:size=512m `
        -e APP=$app -e RCD_SIFT_DEFER_TEXTURE=$defer -e RCD_STRICT_ERRORS=1 `
        -e RCD_PER_KERNEL=1 -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_CONTEXT_OWNS_MODULES=1 `
        -e RCD_NOBLE_WORKER=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 `
        -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro `
        -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro -v "${sm90}:/sm90:ro" `
        -v "${hook}:/hook:ro" -v "${driver}:/driver:ro" -v "${pkg}:/pkg:ro" `
        -v "${tex}:/texture.so:ro" -v "${PSScriptRoot}/texture_apps.py:/apps.py:ro" `
        --entrypoint bash vllm/vllm-openai:v0.6.6 -ec ($cmd.Replace("`r",''))
    if ($LASTEXITCODE) { throw "$app texture test failed ($LASTEXITCODE)" }
}
