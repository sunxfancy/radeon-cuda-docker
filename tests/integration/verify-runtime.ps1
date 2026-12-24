# SPDX-License-Identifier: MPL-2.0
param([switch]$StaticRuntime)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../.."
try {
    if (!(Test-Path '.local/headers/nvidia/cuda_runtime/include/cuda.h')) {
        python -m pip install --target .local/headers --no-deps --platform manylinux2014_x86_64 --only-binary=:all: nvidia-cuda-runtime-cu12==12.8.90
        if ($LASTEXITCODE) { throw 'CUDA header setup failed' }
    }
    New-Item -ItemType Directory -Force .local/app | Out-Null
    docker run --rm --network=none -v "${PWD}/.local/app:/out" nvidia/cuda:12.8.1-base-ubuntu24.04 bash -ec 'cp -L /usr/local/cuda/lib64/libcudart.so.12 /out/'
    if ($LASTEXITCODE) { throw 'Missing base image runtime' }
    # Minimal Clang SDK layout. This fixture has no cuRAND dependency.
    wsl -d Ubuntu -- bash -ec 'cd .local; mkdir -p sdk/include sdk/bin sdk/nvvm; cp -r headers/nvidia/cuda_runtime/include/. sdk/include/; cp -r linux/nvidia/cuda_nvcc/include/crt sdk/include/; cp -r linux/nvidia/cuda_nvcc/nvvm/libdevice sdk/nvvm/; touch sdk/bin/nvcc sdk/include/curand_mtgp32_kernel.h'
    if ($LASTEXITCODE) { throw 'Failed to stage SDK' }
    if ($StaticRuntime) {
        $package = 'cuda-cudart-dev-12-8_12.8.90-1_amd64.deb'
        if (!(Test-Path .local/static.deb)) {
            curl.exe -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/$package" -o .local/static.deb
            if ($LASTEXITCODE) { throw 'Static runtime download failed' }
        }
        if ((Get-FileHash .local/static.deb).Hash -ne 'B9E927A530535631F789098080E5E59BCC3BC2AC368D7C7AF51EA4FBFE8AD7EB') {
            throw 'Unexpected CUDA archive digest'
        }
        wsl -d Ubuntu -- dpkg-deb -x .local/static.deb .local/static
        if ($LASTEXITCODE) { throw 'Static runtime extraction failed' }
        python tools/build_demo.py --static
    } else {
        python tools/build_demo.py
    }
    if ($LASTEXITCODE) { throw 'Clang CUDA compilation failed' }
    $apps = @('demo')
    if ($StaticRuntime) { $apps += 'static' }
    foreach ($app in $apps) {
        $binary = ".local/app/$app"
        $listing = & .local/bin/cuobjdump.exe -lptx $binary 2>&1
        if ("$listing" -notmatch 'No PTX file found') { throw 'Expected a SASS-only application' }
        $deps = wsl -d Ubuntu -- readelf -d $binary
        if ($LASTEXITCODE -or ([bool]($deps -match 'NEEDED.*libcudart') -ne ($app -eq 'demo'))) {
            throw "Unexpected runtime linkage for $app"
        }
        Write-Host "Testing $app"
        $log = & ./tests/integration/run.ps1 -AutoLift -AppBinary $binary nvidia/cuda:12.8.1-base-ubuntu24.04 2>&1
        $log | ForEach-Object { Write-Host "$_" }
        if ($LASTEXITCODE -or @($log | Select-String 'PASS 256/256').Count -ne 4 -or
            @($log | Select-String '\[rcd\] registered (?:CUDA|SASS-only) Fatbin').Count -ne [int]($app -eq 'demo') -or
            @($log | Select-String '\[rcd\] (hit|miss)').Count -ne 1) { throw "Runtime smoke test failed for $app" }
    }
} finally { Pop-Location }
