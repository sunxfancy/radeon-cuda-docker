# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    $image='pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime'
    $id=docker image inspect --format '{{.Id}}' $image
    if ($id -notin @('sha256:40472de84a38292fd1a8f38fbd75ca2e96804c314a18601ec1ccd06bacb525fc','sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee')) {throw 'Unsupported PyTorch image'}
    New-Item -ItemType Directory -Force .local/hook | Out-Null
    docker run --rm --network none -v "${PWD}/.local:/out" $id tar -C /opt/conda/lib/python3.11/site-packages/torch -cf /out/torch-headers.tar include
    if ($LASTEXITCODE) {throw 'Cannot stage torch headers'}
    wsl -d Ubuntu -- bash tests/integration/setup/build-torch-sdpa.sh
    if ($LASTEXITCODE) {throw 'Cannot build native SDPA router'}
} finally {Pop-Location}
