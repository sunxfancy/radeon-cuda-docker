# SPDX-License-Identifier: MPL-2.0
# Build hook targets driver, registration, blas, int8 and fft in the same tree.
# HookDir contains the staged lifter, its version and CUDA tools.
param([Parameter(Mandatory)][string]$HookDir, [Parameter(Mandatory)][string]$DriverDir)
$ErrorActionPreference = 'Stop'
$hook = (Resolve-Path -LiteralPath $HookDir).Path
$driver = (Resolve-Path -LiteralPath $DriverDir).Path
foreach ($file in 'libcuda.so.1','register.so','libcublas.so.12','int8.so','fft.so') {
    if (!(Test-Path -LiteralPath (Join-Path $driver $file) -PathType Leaf)) { throw "Missing $file" }
}
foreach ($file in 'bin/rcd-het','version','bin/cuobjdump','bin/nvdisasm') {
    if (!(Test-Path -LiteralPath (Join-Path $hook $file) -PathType Leaf)) { throw "Missing $file" }
}
docker volume inspect rcd-wsl-721-zluda-caa2cea rcd-math-721 rcd-blas-721 | Out-Null
if ($LASTEXITCODE) { throw 'Missing WSL runtime or math volumes' }
$cmd = 'export LD_LIBRARY_PATH=/driver:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
export ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library
lt=/usr/local/lib/python3.12/dist-packages/nvidia/cublas/lib/libcublasLt.so.12
test -f "$lt"
sha256sum /hook/bin/rcd-het /driver/int8.so /driver/fft.so
exec timeout -k 5 240 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /driver/int8.so:/driver/fft.so:/rcd/zluda/libcufft.so.11:$lt:/driver/register.so:/driver/libcublas.so.12 "$(command -v python3)" -u /probe.py'
docker run --pull never --rm --network none --device /dev/dxg --tmpfs /rcdcache `
    -e RCD_STRICT_ERRORS=1 -e RCD_PER_KERNEL=1 -e RCD_CONTEXT_OWNS_MODULES=1 `
    -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_NOBLE_WORKER=1 -e OMP_NUM_THREADS=1 `
    -e RCD_LIFTER=nbas -e DISABLE_ADDMM_CUDA_LT=1 `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro `
    -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro `
    -v "${driver}:/driver:ro" -v "${hook}:/hook:ro" `
    -v "${PSScriptRoot}/torch_math.py:/probe.py:ro" `
    --entrypoint bash vllm/vllm-openai:v0.6.6 -ec ($cmd.Replace("`r",''))
if ($LASTEXITCODE) { throw "torch_math.py failed ($LASTEXITCODE)" }
