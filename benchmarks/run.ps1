# SPDX-License-Identifier: MPL-2.0
#requires -Version 7.0
[CmdletBinding()]
param(
    [ValidateSet('core','stream','framework','direct','all')]
    [string]$Suite = 'core',
    [string]$Driver = "$PSScriptRoot/../.local/drv/lib",
    [string]$Hook = "$PSScriptRoot/../.local/suite/testhook",
    [string]$Model = "$PSScriptRoot/../.local/llm",
    [string]$Aot = "$PSScriptRoot/../.local/aotriton",
    [string]$Babel = "$PSScriptRoot/../.local/babel",
    [string]$NativePython = 'python',
    [string]$RuntimeVolume = 'rcd-wsl-721-zluda-caa2cea',
    [string]$BlasVolume = 'rcd-blas-721',
    [string]$MathVolume = 'rcd-math-721',
    [string]$SeedVolume,
    [string]$OutputDir = "$PSScriptRoot/../.local/bench-results"
)
$ErrorActionPreference = 'Stop'
$null = New-Item -ItemType Directory -Force -Path $OutputDir
$OutputDir = (Resolve-Path $OutputDir).Path
$Driver = (Resolve-Path $Driver).Path
$common = @('run','--rm','--network','none','--device','/dev/dxg',
    '-e','HSA_ENABLE_DXG_DETECTION=1','-e','RCD_STRICT_ERRORS=1',
    '-v','/usr/lib/wsl/lib:/usr/lib/wsl/lib:ro','-v',"${RuntimeVolume}:/rcd:ro",
    '-v',"${Driver}:/newdrv:ro",'-v',"${PSScriptRoot}:/bench:ro",'--entrypoint','bash')
$cuda = 'nvidia/cuda:12.8.1-devel-ubuntu24.04'
$torch = 'pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime'

function Invoke-Measurement([string]$Name, [string]$Program, [string[]]$Arguments) {
    $log = Join-Path $OutputDir "$Name.txt"
    Write-Host "Running $Name -> $log"
    & $Program @Arguments *> "$log.pending"
    if ($LASTEXITCODE -ne 0) { throw "$Name failed ($LASTEXITCODE). See $log.pending" }
    Move-Item -LiteralPath "$log.pending" -Destination $log -Force
}
function Assert-Volume([string]$Name) {
    docker volume inspect $Name > $null
    if ($LASTEXITCODE) { throw "Missing Docker volume $Name" }
}
Assert-Volume $RuntimeVolume
if ($Suite -in 'stream','all') {
    $Babel = (Resolve-Path $Babel).Path
    Invoke-Measurement stream docker ($common + @('-v',"${Babel}:/src:ro",$cuda,'/bench/stream.sh'))
}
if ($Suite -eq 'stream') { return }
Assert-Volume $BlasVolume
Assert-Volume $MathVolume
$common += @('-v',"${BlasVolume}:/blas:ro",'-v',"${MathVolume}:/math:ro")
if ($Suite -in 'core','all') {
    Invoke-Measurement micro docker ($common + @($cuda,'/bench/micro.sh'))
    foreach ($case in 'gemm','fft') {
        Invoke-Measurement $case docker ($common + @('-e','ROCFFT_RTC_PROCESS=0','-e','OPENBLAS_NUM_THREADS=4',
            'pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime','/bench/lib.sh',$case))
    }
}
if ($Suite -eq 'core') { return }
$Hook = (Resolve-Path $Hook).Path
$common += @('-v',"${Hook}:/hook:ro",'-e','RCD_PER_KERNEL=1','-e','RCD_CONTEXT_OWNS_MODULES=1',
    '-e','RCD_NOBLE_WORKER=1','-e','RCD_LIFTER=nbas','-e','DISABLE_ADDMM_CUDA_LT=1','-e','OMP_NUM_THREADS=1')
if ($Suite -in 'framework','all') {
    $Model = (Resolve-Path $Model).Path
    $Aot = (Resolve-Path $Aot).Path
    $flash = (Resolve-Path "$PSScriptRoot/../hook/aot_flash.py").Path
    $cache = (New-Item -ItemType Directory -Force -Path "$OutputDir/cache").FullName
    $flags = $common + @('-v',"${Model}:/model:ro",'-v',"${Aot}:/aot:ro",'-v',"${flash}:/tmp/aot_flash.py:ro",
        '-v',"${cache}:/rcdcache",'-e','RCD_AOT_QUIET=1','-e','RCD_EXPERIMENTAL_SM90=1')
    if ($SeedVolume) {
        Assert-Volume $SeedVolume
        $flags += @('-v',"${SeedVolume}:/seed:ro")
    }
    Invoke-Measurement adapter docker ($flags + @($torch,'/bench/aot.sh'))
    Invoke-Measurement cuda-qwen docker ($flags + @('--shm-size=1g','-e','STEPS=64',$torch,'/bench/aot.sh','qwen'))
    $previous = $env:RCD_MODEL
    try {
        $env:RCD_MODEL = $Model
        Invoke-Measurement native-qwen $NativePython @('-u',"$PSScriptRoot/ops.py",'qwen')
        Invoke-Measurement native $NativePython @('-u',"$PSScriptRoot/ops.py")
    } finally { $env:RCD_MODEL = $previous }
}
if ($Suite -in 'direct','all') {
    Invoke-Measurement direct docker ($common + @('--tmpfs','/rcdcache','-e','DIRECT=1',$torch,'/bench/torch.sh'))
}
