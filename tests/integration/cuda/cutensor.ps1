# SPDX-License-Identifier: MPL-2.0
# Use dedicated trusted cache directories. Cold-start compilation can take tens of minutes.
param(
    [Parameter(Mandatory)][string]$ProviderDir,
    [Parameter(Mandatory)][string]$DriverDir,
    [Parameter(Mandatory)][string]$HookDir,
    [Parameter(Mandatory)][string]$Worker,
    [Parameter(Mandatory)][string]$LiftCache,
    [Parameter(Mandatory)][string]$DeviceCache,
    [string]$RuntimeVolume='rcd-wsl-721-zluda-caa2cea'
)
$ErrorActionPreference='Stop'
$adapter=Resolve-Path "$PSScriptRoot/../../../hook/src/experimental/cutensor_lt.c"
$cmd=@'
export HIPBLASLT_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/hipblaslt/library
export ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
gcc -I/usr/local/cuda/include /ct.c -L/usr/local/cuda/lib64 -Wl,-rpath-link,/usr/local/cuda/lib64 -lcutensor -lcudart -o /tmp/contract
gcc -Wall -Wextra -Werror -O2 -shared -fPIC -I/usr/local/cuda/include /lt.c -o /tmp/lt.so -ldl
export LD_LIBRARY_PATH=/provider:/driver:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
exec timeout -k 4 3600 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /tmp/lt.so:libcudart.so.12 /tmp/contract
'@
docker run --pull never --rm --network none --device /dev/dxg `
    -e XDG_CACHE_HOME=/zcache -e RCD_TRACE_LOAD=1 -e RCD_MULTI_CUBIN=1 -e RCD_STRICT_ERRORS=1 `
    -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_CONTEXT_OWNS_MODULES=1 -e OMP_NUM_THREADS=1 `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v "${RuntimeVolume}:/rcd:ro" `
    -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro `
    -v "$(Resolve-Path $ProviderDir):/provider:ro" -v "$(Resolve-Path $DriverDir):/driver:ro" `
    -v "$(Resolve-Path $HookDir):/hook:ro" -v "$(Resolve-Path $Worker):/hook/bin/rcd-het:ro" `
    -v "$(Resolve-Path $LiftCache):/rcdcache" -v "$(Resolve-Path $DeviceCache):/zcache" `
    -v "${adapter}:/lt.c:ro" -v "$PSScriptRoot/cutensor.c:/ct.c:ro" `
    --entrypoint bash nvcr.io/nvidia/tritonserver:24.12-py3 -ec ($cmd.Replace([string][char]13,''))
exit $LASTEXITCODE
