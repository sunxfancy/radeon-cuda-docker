# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../.."
try {
    foreach ($target in 'core','core_runtime','pitched','pitched_runtime','streams') {
        $link=if ($target.EndsWith('_runtime')) {'.local/app/libcudart.so.12'} else {'-ldl'}
        $file=$target.Replace('_','-')
        wsl -d Ubuntu -- g++ -I.local/sdk/include -O2 "tests/integration/cuda/$target.cpp" $link -o ".local/app/$file"
        if ($LASTEXITCODE) {throw "Failed to compile $target"}
    }

    $image='nvidia/cuda:12.8.1-base-ubuntu24.04'
    $volume='rcd-wsl-721-zluda-caa2cea:/rcd:ro'
    $libs='/hook:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64'
    $gpu=@('--rm','--network=none','--device=/dev/dxg','-v','/usr/lib/wsl/lib:/usr/lib/wsl/lib:ro',
           '-v',$volume,'-e','HSA_ENABLE_DXG_DETECTION=1','-e',"LD_LIBRARY_PATH=$libs",
           '-v',"${PWD}/.local/hook:/hook:ro",'-v',"${PWD}/.local/app:/cases:ro",'--tmpfs','/rcdcache')
    docker run --rm --network=none -v $volume -v "${PWD}/.local/app:/cases" $image cp -L /rcd/zluda/libcuda.so.1 /cases/driver.elf
    if ($LASTEXITCODE) { throw 'Driver inspection setup failed' }
    docker run -e RCD_API_AUDIT=1 -e LD_PRELOAD=/hook/register.so @gpu $image bash -c '/cases/demo && /cases/static' > .local/audit.log 2>&1
    if ($LASTEXITCODE) { throw 'See .local/audit.log' }
    wsl -d Ubuntu -- python3 tools/api_inventory.py .local/app/libcudart.so.12 .local/app/driver.elf .local/inventory .local/audit.log
    if ($LASTEXITCODE) { throw 'Inventory failed' }
    if (Test-Path vendor/ZLUDA/.git) {
        python hook/tools/zluda_routes.py vendor/ZLUDA --check
        if ($LASTEXITCODE) { throw 'ZLUDA route snapshot differs' }
    }
    wsl -d Ubuntu -- python3 hook/tools/generate_api.py --check
    if ($LASTEXITCODE) { throw 'Stream policy drift' }
    docker run @gpu $image bash -ec '/cases/streams && /cases/pitched && /cases/pitched-runtime && /cases/core pool && /cases/core managed && /cases/core graph && /cases/core nodes && /cases/core-runtime'
    if ($LASTEXITCODE) { throw 'Core driver/runtime regression failed' }

    $splitLog = docker run -e LD_PRELOAD=/hook/register.so -e RCD_PER_KERNEL=1 @gpu $image bash -c '/cases/demo && /cases/demo' 2>&1
    if ($LASTEXITCODE -or @($splitLog | Select-String 'PASS 256/256').Count -ne 8 -or
        @($splitLog | Select-String '\[rcd\] miss ').Count -ne 2 -or
        @($splitLog | Select-String '\[rcd\] hit ').Count -ne 2) {
        $splitLog
        throw 'Per-kernel isolation or cache reuse failed'
    }
    Write-Output 'PASS per-kernel isolation and cache reuse'
} finally { Pop-Location }
