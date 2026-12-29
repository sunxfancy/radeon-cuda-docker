# SPDX-License-Identifier: MPL-2.0
param([Parameter(Mandatory)][string]$HookDir,
      [string]$Registration = (Join-Path $HookDir register.so),
      [switch]$Flash,
      [string]$DriverDir = $HookDir)
$probe = if ($Flash) { 'vllm_flash.py' } else { 'vllm_silu.py' }
$ErrorActionPreference = 'Stop'
$hook = (Resolve-Path -LiteralPath $HookDir).Path
$driver = (Resolve-Path -LiteralPath $DriverDir).Path
$reg = (Resolve-Path -LiteralPath $Registration).Path
foreach ($file in 'libcuda.so.1','bin/rcd-het','version','bin/cuobjdump','bin/nvdisasm') {
    if (!(Test-Path -LiteralPath (Join-Path $hook $file) -PathType Leaf)) { throw "Missing $file" }
}
docker volume inspect rcd-wsl-721-zluda-caa2cea rcd-math-721 rcd-blas-721 | Out-Null
if ($LASTEXITCODE) { throw 'Missing WSL runtime or math volumes' }
$cmd = 'export LD_LIBRARY_PATH=/driver:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
sha256sum /hook/bin/rcd-het /registration.so
exec timeout -k 5 240 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /registration.so "$(command -v python3)" -u /probe.py'
docker run --pull never --rm --network none --device /dev/dxg --tmpfs /rcdcache `
    -e RCD_STRICT_ERRORS=1 -e RCD_PER_KERNEL=1 -e RCD_CONTEXT_OWNS_MODULES=1 `
    -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_NOBLE_WORKER=1 -e OMP_NUM_THREADS=1 `
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro `
    -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro `
    -v "${driver}:/driver:ro" -v "${hook}:/hook:ro" -v "${reg}:/registration.so:ro" `
    -v "${PSScriptRoot}/${probe}:/probe.py:ro" `
    -v "${PSScriptRoot}/vllm_flash_decode.py:/vllm_flash_decode.py:ro" `
    --entrypoint bash vllm/vllm-openai:v0.6.6 -ec ($cmd.Replace("`r",''))
if ($LASTEXITCODE) { throw "$probe failed ($LASTEXITCODE)" }
