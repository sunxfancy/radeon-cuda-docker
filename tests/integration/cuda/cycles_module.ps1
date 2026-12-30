# SPDX-License-Identifier: MPL-2.0
# Use Blender 4.3's decompressed kernel_sm_86.cubin, not a rebuilt PTX file.
param(
    [Parameter(Mandatory)][string]$Cubin,
    [Parameter(Mandatory)][string]$ProviderDir,
    [Parameter(Mandatory)][string]$DriverDir,
    [Parameter(Mandatory)][string]$HookDir,
    [Parameter(Mandatory)][string]$Worker,
    [switch]$IncludeBackground,
    [string]$RuntimeVolume='rcd-wsl-721-zluda-caa2cea'
)
$ErrorActionPreference='Stop'
$cmd=@'
export LD_LIBRARY_PATH=/driver:/hook:/provider:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:$LD_LIBRARY_PATH
exec timeout -k 4 "$PROBE_TIMEOUT" /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH "$(command -v python3)" -u /probe.py /cycles.cubin ${IMAGE_ONLY:-}
'@
$entries='kernel_gpu_filter_color_postprocess,kernel_gpu_film_convert_float4'
$mode='--image-only'
$seconds=120
if ($IncludeBackground) {
    $entries+=',kernel_gpu_shader_eval_background'
    $mode=''
    $seconds=600
}
docker run --pull never --rm --network none --tmpfs /rcdcache:size=192m --device /dev/dxg `
    -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_TRACE_LOAD=1 -e RCD_SM86_FILE=/cycles.cubin `
    -e "RCD_SM86_ENTRIES=$entries" -e "IMAGE_ONLY=$mode" -e "PROBE_TIMEOUT=$seconds" `
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v "${RuntimeVolume}:/rcd:ro" `
    -v "$(Resolve-Path $ProviderDir):/provider:ro" -v "$(Resolve-Path $DriverDir):/driver:ro" `
    -v "$(Resolve-Path $HookDir):/hook:ro" -v "$(Resolve-Path $Worker):/hook/bin/rcd-het:ro" `
    -v "$(Resolve-Path $Cubin):/cycles.cubin:ro" -v "$PSScriptRoot/cycles_module.py:/probe.py:ro" `
    --entrypoint bash vllm/vllm-openai:v0.6.6 -ec ($cmd.Replace([string][char]13,''))
exit $LASTEXITCODE
