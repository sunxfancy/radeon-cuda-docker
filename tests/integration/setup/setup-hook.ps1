# SPDX-License-Identifier: MPL-2.0
param([string]$RustLift)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    if (!(Test-Path .local/headers/nvidia/cuda_runtime/include/cuda.h)) {
        python -m pip install --target .local/headers --no-deps --platform manylinux2014_x86_64 --only-binary=:all: nvidia-cuda-runtime-cu12==12.8.90
        if ($LASTEXITCODE) { throw 'CUDA headers unavailable' }
    }
    if (!(Test-Path .local/linux/nvidia/cu13/bin/nvdisasm)) {
        python -m pip install --target .local/linux --only-binary=:all: --no-deps --platform manylinux2014_x86_64 nvidia-cuda-nvdisasm==13.5.76 nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-cuobjdump==13.5.76
        if ($LASTEXITCODE) { throw 'Tool download failed' }
    }
    $dir = '.local/hook'
    New-Item -ItemType Directory -Force "$dir/bin" | Out-Null
    Copy-Item .local/linux/nvidia/cu13/bin/nvdisasm,.local/linux/nvidia/cu13/bin/cuobjdump,.local/linux/nvidia/cuda_nvcc/bin/ptxas "$dir/bin" -Force
    if (!$RustLift) {
        wsl -d Ubuntu -- cargo build --release --locked --manifest-path lift/Cargo.toml
        if ($LASTEXITCODE) { throw 'Rust worker build failed. Install Rust 1.89+ in Ubuntu or specify -RustLift.' }
        $RustLift='lift/target/release/rcd-het'
    }
    Copy-Item -LiteralPath $RustLift -Destination "$dir/bin/rcd-het" -Force
    & "$PSScriptRoot/build-hook.ps1" -Target driver
    Copy-Item build/hook/lib/libcuda.so.1,build/hook/lib/register.so,build/hook/lib/texture.so $dir -Force
    Copy-Item "$dir/libcuda.so.1" "$dir/libcuda.so" -Force
    # Ignore unrelated add-ons and stale files from older installations.
    $runtimeFiles=@('libcuda.so','libcuda.so.1','register.so','texture.so','bin/rcd-het',
        'bin/cuobjdump','bin/nvdisasm','bin/ptxas')
    $runtimeFiles | ForEach-Object { (Get-FileHash -LiteralPath "$dir/$_").Hash } |
        Set-Content "$dir/version" -Encoding ascii
} finally { Pop-Location }
