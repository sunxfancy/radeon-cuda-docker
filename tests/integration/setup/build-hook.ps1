# SPDX-License-Identifier: MPL-2.0
# Build only the requested Linux target. Keep staging separate from CMake so
# experimental drivers never replace the default libcuda.so.1.
param(
    [Parameter(Mandatory)]
    [ValidateSet('driver','deferred','sm90','blas','dnn','dnn9','graph','flash')]
    [string]$Target,
    [switch]$Stage
)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    if ($Stage -and $Target -notin 'sm90','deferred','blas','dnn9') {
        throw "Use the dedicated setup script for $Target"
    }
    $driver=$Target -in @('driver','deferred','sm90')
    $build=if ($driver) {'build/hook'} else {'build/hook-addons'}
    $enabled=if ($driver) {'ON'} else {'OFF'}
    wsl -d Ubuntu -- cmake -S hook -B $build "-DRCD_BUILD_DRIVER=$enabled"
    if ($LASTEXITCODE) {throw "Hook configuration failed for $Target"}
    $targets=@($Target)
    if ($Target -eq 'driver') { $targets+=@('registration','software_texture') }
    wsl -d Ubuntu -- cmake --build $build --parallel 4 --target @targets
    if ($LASTEXITCODE) {throw "Hook compilation failed for $Target"}
    if ($Stage) {
        $dest=@{sm90='hook/sm90'; deferred='hook/trt-experimental'; blas='blas-hook'; dnn9='hook'}[$Target]
        $out=New-Item -ItemType Directory -Force ".local/$dest"
        if ($driver) {
            foreach ($name in 'libcuda.so.1','libcuda.so') {
                Copy-Item -LiteralPath "$build/lib/$Target/libcuda.so.1" -Destination (Join-Path $out.FullName $name) -Force
            }
        } else {
            $file=if ($Target -eq 'blas') {'libcublas.so.12'} else {'dnn9.so'}
            Copy-Item -LiteralPath "$build/lib/$file" -Destination $out.FullName -Force
        }
    }
} finally {Pop-Location}
