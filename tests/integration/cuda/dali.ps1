# SPDX-License-Identifier: MPL-2.0
# The linked unit index and mangled family are specific to this DALI build.
param(
    [Parameter(Mandatory)][string]$ProviderDir,
    [Parameter(Mandatory)][string]$Sm90Dir,
    [Parameter(Mandatory)][string]$DriverDir,
    [Parameter(Mandatory)][string]$HookDir,
    [Parameter(Mandatory)][string]$Jpeg,
    [string]$RuntimeVolume='rcd-wsl-721-zluda-caa2cea'
)
$ErrorActionPreference='Stop'
$cmd=@'
export PYTHONPATH=/opt/tritonserver/backends/dali/wheel/dali:$PYTHONPATH
export LD_LIBRARY_PATH=/provider:/newdrv:/driver:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH
exec timeout -k 4 120 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /driver/register.so:/driver/libcublas.so.12:libcudart.so.12 "$(command -v python3)" -u /apps.py dali /input.jpg
'@
docker run --pull never --rm --network none --tmpfs /rcdcache:size=192m --device /dev/dxg `
    -e DALI_DISABLE_NVML=1 -e DALI_USE_DEVICE_MEM_POOL=false -e DALI_USE_PINNED_MEM_POOL=false -e DALI_USE_VMM=false `
    -e RCD_TRACE_LOAD=1 -e RCD_EXPERIMENTAL_SM90=1 -e RCD_STREAM_CONTEXT=1 `
    -e RCD_LINKED_DSO=/opt/tritonserver/backends/dali/wheel/dali/nvidia/dali/libdali_kernels.so `
    -e RCD_LINKED_UNIT=8 -e RCD_LINKED_ENTRY=_ZN4dali7kernels10resampling30BatchedSeparableResampleKernel `
    -e RCD_STRICT_ERRORS=1 -e RCD_PER_KERNEL=1 -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_CONTEXT_OWNS_MODULES=1 `
    -e RCD_NOBLE_WORKER=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v "${RuntimeVolume}:/rcd:ro" -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro `
    -v "$(Resolve-Path $ProviderDir):/provider:ro" -v "$(Resolve-Path $Sm90Dir):/newdrv:ro" `
    -v "$(Resolve-Path $HookDir):/hook:ro" -v "$(Resolve-Path $DriverDir):/driver:ro" `
    -v "$(Resolve-Path $Jpeg):/input.jpg:ro" -v "$PSScriptRoot/extra_apps.py:/apps.py:ro" `
    --entrypoint bash nvcr.io/nvidia/tritonserver:24.12-py3 -ec ($cmd.Replace([string][char]13,''))
exit $LASTEXITCODE
