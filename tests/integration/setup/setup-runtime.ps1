# SPDX-License-Identifier: MPL-2.0
param([string]$Volume='rcd-wsl-721-zluda-ddfd719e-1223',[switch]$Offline)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
if ($Volume -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_.-]+$') { throw 'Invalid volume name' }
$image='nvidia/cuda:12.8.1-base-ubuntu24.04'
Push-Location "$PSScriptRoot/../../.."
try {
    $os=docker info --format '{{.OSType}}'
    if ($LASTEXITCODE -or $os -ne 'linux') {throw 'Start Docker Desktop in Linux container mode'}
    docker image inspect $image *> $null
    if ($LASTEXITCODE) {
        if ($Offline) {throw "Missing $image"}
        docker pull $image
        if ($LASTEXITCODE) {throw 'Image pull failed'}
    }
    docker volume inspect $Volume *> $null
    if ($LASTEXITCODE) {
        $cache=New-Item -ItemType Directory -Force .local/runtime-721
        $options=@()
        if ($Offline) { $options+='--offline' }
        python "$PSScriptRoot/../../../tools/packages/fetch_runtime.py" @options
        if ($LASTEXITCODE) {throw 'Runtime archive verification failed'}
        wsl -d Ubuntu -- bash tests/integration/setup/build-probes.sh
        if ($LASTEXITCODE) {throw 'Check Ubuntu gcc and system library prerequisites'}
        docker volume create $Volume | Out-Null
        if ($LASTEXITCODE) {throw 'Volume creation failed'}
        docker run --rm --network none -v "${Volume}:/rcd" -v "$($cache.FullName):/packages:ro" -v "${PWD}/tests/integration/setup/stage-runtime.sh:/stage-runtime.sh:ro" -v "${PWD}/examples:/examples:ro" $image bash /stage-runtime.sh
        if ($LASTEXITCODE) {throw "Incomplete volume $Volume. Inspect it before retrying with a new name."}
    } else {Write-Output "Reusing existing volume $Volume without changes"}
    & "$PSScriptRoot/../run.ps1" -Volume $Volume $image /rcd/runtime
    if ($LASTEXITCODE) {throw 'Runtime test failed'}
    & "$PSScriptRoot/../run.ps1" -Volume $Volume $image /rcd/probe /rcd/store_tid.ptx
    if ($LASTEXITCODE) {throw 'PTX test failed'}
} finally {Pop-Location}
