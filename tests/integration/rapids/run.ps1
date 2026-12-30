# SPDX-License-Identifier: MPL-2.0
param([Parameter(Mandatory)][string]$HookDir,
      [string]$Registration = (Join-Path $HookDir register.so),
      [string]$Sm90Dir = (Join-Path $HookDir sm90),
      [string]$BlasHook,
      [ValidateSet('random','spectral')][string]$UmapInit,
      [ValidateSet('pagerank','xgboost')][string]$Workload)
$ErrorActionPreference = 'Stop'
$hook = (Resolve-Path -LiteralPath $HookDir).Path
$reg = (Resolve-Path -LiteralPath $Registration).Path
$sm90 = (Resolve-Path -LiteralPath $Sm90Dir).Path
foreach ($lib in 'libcuda.so','libcuda.so.1') {
    if (!(Test-Path -LiteralPath (Join-Path $sm90 $lib) -PathType Leaf)) { throw "Missing $lib" }
}
docker volume inspect rcd-wsl-721-zluda-caa2cea rcd-math-721 rcd-blas-721 | Out-Null
if ($LASTEXITCODE) { throw 'Missing WSL runtime or math volumes' }
$cmd = 'export LD_LIBRARY_PATH=/sm90:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
sha256sum /hook/bin/rcd-het /registration.so /sm90/libcuda.so.1
exec timeout -k 5 180 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /registration.so:/opt/conda/lib/libcudart.so.12 /opt/conda/bin/python -u /probe.py'
$probe = 'frame.py'
$extra = @()
if ($BlasHook) {
    $probe = 'vectors.py'
    $blas = (Resolve-Path -LiteralPath $BlasHook).Path
    $extra = @('-v', "${blas}:/blas-hook.so:ro", '-e', 'ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library')
    # Explicitly bind the provider before Conda resolves libcublas.so.
    $cmd = $cmd.Replace('--preload /registration.so:', '--preload /blas-hook.so:/blas/opt/rocm-7.2.1/lib/librocblas.so.5:/registration.so:/rcd/zluda/libcublas.so:')
}
if ($UmapInit) {
    if (!$BlasHook) { throw 'UMAP requires -BlasHook' }
    $probe = 'embedding.py'
    $extra += @('--shm-size', '192m', '-e', "UMAP_INIT=$UmapInit")
}
if ($Workload) {
    if ($UmapInit) { throw 'Choose either -UmapInit or -Workload' }
    $probe = 'applications.py'
    $extra += @('--shm-size', '192m', '-e', "WORKLOAD=$Workload")
    if ($Workload -eq 'xgboost') {
        # Cold compilation of multiple full PTX modules can exceed three minutes.
        $cmd = $cmd.Replace('timeout -k 5 180', 'timeout -k 5 420')
    }
}
docker run --pull never --rm --network none --device /dev/dxg --tmpfs /rcdcache:size=512m @extra `
    -e RCD_STRICT_ERRORS=1 -e RCD_PER_KERNEL=1 -e RCD_EXPERIMENTAL_SM90=1 `
    -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_CONTEXT_OWNS_MODULES=1 -e RCD_NOBLE_WORKER=1 `
    -e NUMBA_CUDA_USE_NVIDIA_BINDING=1 -e OMP_NUM_THREADS=1 -e CUPY_COMPILE_WITH_PTX=1 `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro `
    -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro `
    -v "${hook}:/hook:ro" -v "${reg}:/registration.so:ro" -v "${sm90}:/sm90:ro" `
    -v "${PSScriptRoot}/${probe}:/probe.py:ro" --entrypoint bash `
    rapidsai/base:24.12-cuda12.5-py3.12 -ec ($cmd.Replace("`r",''))
if ($LASTEXITCODE) { throw "$probe regression failed ($LASTEXITCODE)" }
