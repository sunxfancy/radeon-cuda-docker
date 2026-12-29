# SPDX-License-Identifier: MPL-2.0
param([Parameter(Mandatory)][string]$ModelDir,
      [Parameter(Mandatory)][string]$HookDir,
      [Parameter(Mandatory)][string]$DriverDir)
$ErrorActionPreference='Stop'
$model=(Resolve-Path -LiteralPath $ModelDir).Path
$hook=(Resolve-Path -LiteralPath $HookDir).Path
$driver=(Resolve-Path -LiteralPath $DriverDir).Path
$img='vllm/vllm-openai:v0.6.6'
$log=Join-Path ([IO.Path]::GetTempPath()) "vllm-qwen-$PID.log"
Write-Host "Log $log"
$cmd='export ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library; export PYTHONUNBUFFERED=1; export LD_LIBRARY_PATH=/newdrv:/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$LD_LIBRARY_PATH; sha256sum /hook/bin/rcd-het; which python || true; '
$cmd+='py=$(command -v python || command -v python3); timeout -k 5 180 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH --preload /new.so:/newdrv/libcublas.so.12 "$py" /job/probe.py gpu'
docker run --pull never --rm --network none -e VLLM_ATTENTION_BACKEND=FLASH_ATTN -e DISABLE_ADDMM_CUDA_LT=1 -e RCD_STRICT_ERRORS=1 -v "${driver}/register.so:/new.so:ro" -e RCD_PER_KERNEL=1 -v "${driver}:/newdrv:ro" --device /dev/dxg -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro -v "${hook}:/hook:ro" -e HSA_ENABLE_DXG_DETECTION=1 -e RCD_CONTEXT_OWNS_MODULES=1 -e RCD_NOBLE_WORKER=1 -e RCD_LIFTER=nbas --tmpfs /rcdcache -v rcd-math-721:/math:ro -v rcd-blas-721:/blas:ro -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e VLLM_HOST_IP=127.0.0.1 -e VLLM_TARGET_DEVICE=cuda -v "${model}:/model:ro" -e VLLM_NO_USAGE_STATS=1 -e CUPY_COMPILE_WITH_PTX=1 -v "${PSScriptRoot}/vllm_qwen.py:/job/probe.py:ro" --entrypoint bash $img -c $cmd *> $log
$rc=$LASTEXITCODE
Get-Content $log -Tail 8
if ($rc -ne 0 -or (Select-String -Quiet -LiteralPath $log -Pattern 'launch failed|failed to recover SM80 CUBIN') -or
    !(Select-String -Quiet -LiteralPath $log -Pattern 'selected .*flash_fwd_splitkv_kernel') -or
    !(Select-String -Quiet -LiteralPath $log -Pattern '^TOKENS ')) {
    throw "Qwen compatibility test failed ($rc)"
}
