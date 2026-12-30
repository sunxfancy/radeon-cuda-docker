# SPDX-License-Identifier: MPL-2.0
param([Parameter(Mandatory)][string]$HookDir,
      [Parameter(Mandatory)][string]$DriverDir,
      [Parameter(Mandatory)][string]$Assets,
      [ValidateSet('palette','whisper','shuffle','segment','flow')]
      [string[]]$Cases = @('palette','whisper','shuffle','segment','flow'))
$ErrorActionPreference = 'Stop'
$hook = (Resolve-Path -LiteralPath $HookDir).Path
$driver = (Resolve-Path -LiteralPath $DriverDir).Path
$data = (Resolve-Path -LiteralPath $Assets).Path
foreach ($file in 'libcuda.so.1','register.so','libcublas.so.12','graph.so','dnn.so','fft.so') {
    if (!(Test-Path -LiteralPath (Join-Path $driver $file) -PathType Leaf)) { throw "Missing $file" }
}
foreach ($file in 'bin/rcd-het','version','bin/cuobjdump','bin/nvdisasm') {
    if (!(Test-Path -LiteralPath (Join-Path $hook $file) -PathType Leaf)) { throw "Missing $file" }
}
docker volume inspect rcd-wsl-721-zluda-caa2cea rcd-math-721 rcd-blas-721 rcd-dnn-721 | Out-Null
if ($LASTEXITCODE) { throw 'Missing one or more runtime volumes' }
$cmd = 'export LD_LIBRARY_PATH=/dnn/opt/rocm-7.2.1/lib:/driver:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
if [ "$CASE" = whisper ]; then
    test -f /driver/sm90/libcuda.so.1
    export LD_LIBRARY_PATH=/driver/sm90:$LD_LIBRARY_PATH RCD_NVRTC_SM80=1
fi
export ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library
sha256sum /hook/bin/rcd-het /driver/register.so
exec timeout -k 5 180 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /driver/fft.so:/rcd/zluda/libcufft.so.11:/driver/graph.so:/dnn/opt/rocm-7.2.1/lib/librocrand.so.1:/driver/dnn.so:/rcd/zluda/libcudnn.so.9:/driver/register.so:/driver/libcublas.so.12 "$(command -v python3)" -u /probe.py "$CASE"'
foreach ($case in $Cases) {
    docker run --pull never --rm --network none --device /dev/dxg --tmpfs /rcdcache `
        -e CASE=$case -e RCD_STRICT_ERRORS=1 -e RCD_PER_KERNEL=1 -e RCD_CONTEXT_OWNS_MODULES=1 `
        -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_NOBLE_WORKER=1 -e OMP_NUM_THREADS=1 `
        -e RCD_LIFTER=nbas -e DISABLE_ADDMM_CUDA_LT=1 -e HF_HUB_OFFLINE=1 `
        -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro `
        -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro -v rcd-dnn-721:/dnn:ro `
        -v "${driver}:/driver:ro" -v "${hook}:/hook:ro" -v "${data}:/assets:ro" `
        -v "${PSScriptRoot}/five_apps.py:/probe.py:ro" `
        --entrypoint bash vllm/vllm-openai:v0.6.6 -ec ($cmd.Replace("`r",''))
    if ($LASTEXITCODE) { throw "$case failed ($LASTEXITCODE)" }
}
