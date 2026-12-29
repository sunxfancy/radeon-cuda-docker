# SPDX-License-Identifier: MPL-2.0
param([Parameter(Mandatory)][string]$HookDir,
      [Parameter(Mandatory)][string]$BuildLib,
      [Parameter(Mandatory)][string]$Packages,
      [Parameter(Mandatory)][string]$SolverLib)
$ErrorActionPreference = 'Stop'
$hook = (Resolve-Path -LiteralPath $HookDir).Path
$build = (Resolve-Path -LiteralPath $BuildLib).Path
$pkg = (Resolve-Path -LiteralPath $Packages).Path
$solver = (Resolve-Path -LiteralPath $SolverLib).Path
foreach ($file in 'sm90/libcuda.so.1','cupy/libcusolver.so.11','register.so') {
    if (!(Test-Path -LiteralPath (Join-Path $build $file) -PathType Leaf)) { throw "Missing $file" }
}
docker volume inspect rcd-wsl-721-zluda-caa2cea rcd-math-721 rcd-blas-721 | Out-Null
if ($LASTEXITCODE) { throw 'Missing WSL runtime or math volumes' }
$cmd = 'export LD_LIBRARY_PATH=/adapter:/solver:/sm90:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(echo /opt/conda/lib/python3.11/site-packages/nvidia/*/lib | tr " " ":")
sha256sum /hook/bin/rcd-het /registration.so /sm90/libcuda.so.1 /adapter/libcusolver.so.11
exec timeout -k 5 300 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /registration.so:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12 /opt/conda/bin/python -u /tests/check.py'
docker run --pull never --rm --network none --device /dev/dxg --tmpfs /rcdcache:size=512m `
    -e RCD_STRICT_ERRORS=1 -e RCD_PER_KERNEL=1 -e RCD_EXPERIMENTAL_SM90=1 `
    -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_CONTEXT_OWNS_MODULES=1 -e RCD_NOBLE_WORKER=1 `
    -e PYTHONPATH=/packages -e OMP_NUM_THREADS=1 -e CUPY_COMPILE_WITH_PTX=1 -e ROCFFT_RTC_PROCESS=0 `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro `
    -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro `
    -v "${hook}:/hook:ro" -v "${build}/register.so:/registration.so:ro" `
    -v "${build}/sm90:/sm90:ro" -v "${build}/cupy:/adapter:ro" `
    -v "${pkg}:/packages:ro" -v "${solver}:/solver:ro" -v "${PSScriptRoot}:/tests:ro" `
    --entrypoint bash pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime -ec ($cmd.Replace("`r",''))
if ($LASTEXITCODE) { throw "CuPy regression failed ($LASTEXITCODE)" }
