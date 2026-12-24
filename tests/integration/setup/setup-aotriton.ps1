# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    $root=(New-Item -ItemType Directory -Force .local/aotriton).FullName
    $release='https://github.com/ROCm/aotriton/releases/download/0.15b/aotriton-0.15b'
    $assets=@(
        @('manylinux_2_28_x86_64-rocm7.2-shared','6b70339be879ca7ba03c145f54ec213503ea97b955df3c96755e7f0b3235b6c3'),
        @('images-amd-gfx120x','4605621b2422e4a3b28b3357d70e60c55ca57de6179df0a9788ef0b487eda64b')
    )
    foreach ($asset in $assets) {
        $name,$sha=$asset
        $archive=".local/aotriton-$name.tar.gz"
        if (!(Test-Path $archive) -or (Get-FileHash $archive).Hash -ne $sha) {
            curl.exe -fsSL --retry 3 "$release-$name.tar.gz" -o "$archive.partial"
            if ($LASTEXITCODE -or (Get-FileHash "$archive.partial").Hash -ne $sha) {throw "Download or SHA256 failed: $name"}
            Move-Item -LiteralPath "$archive.partial" -Destination $archive -Force
        }
        if ($name -like 'images-*') {tar -xf $archive -C .local}
        else {tar -xf $archive -C .local aotriton/include aotriton/lib/libaotriton_v2.so.0.15.0}
        if ($LASTEXITCODE) {throw "Extraction failed: $name"}
    }
    docker volume inspect rcd-graph-std | Out-Null
    if ($LASTEXITCODE) {throw 'Run setup-graph.ps1 first'}
    docker run --rm --network none -v rcd-graph-std:/std:ro -v "${root}:/aot" --entrypoint sh pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime -ec 'cp -r /std/opt/rocm-7.2.1/include/hip /aot/include/'
    if ($LASTEXITCODE) {throw 'Missing HIP headers'}
    & "$PSScriptRoot/build-hook.ps1" -Target flash
    Copy-Item build/hook-addons/lib/flash.so .local/aotriton/lib/ -Force
} finally {Pop-Location}
