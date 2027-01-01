# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    foreach ($entry in @(
        @('poly', 'https://github.com/sgrauerg/polybenchGpu.git', '5584aaa7d0be810ff5eb0b61c49fb64ecc81ba4c'),
        @('samples', 'https://github.com/NVIDIA/cuda-samples.git', 'db3eea23946bca2e90a75eca2b5b3e07158a9e11')
    )) {
        $name, $url, $revision = $entry
        $path = ".local/$name"
        if (!(Test-Path $path)) {
            git init $path
            if ($LASTEXITCODE) { throw "Cannot initialize $path" }
            git -C $path fetch --depth 1 $url $revision
            if ($LASTEXITCODE) { throw "Cannot fetch $url" }
            git -C $path checkout --detach FETCH_HEAD
            if ($LASTEXITCODE) { throw "Cannot check out $revision" }
        }
        if ((git -C $path rev-parse HEAD) -ne $revision -or (git -C $path status --porcelain)) {
            throw "Expected clean $path at $revision"
        }
    }
    docker volume inspect rcd-wsl-721-zluda-caa2cea | Out-Null
    if ($LASTEXITCODE) { throw 'Missing WSL runtime volume' }
    docker run --rm --network none --device=/dev/dxg `
        -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro `
        -v rcd-wsl-721-zluda-caa2cea:/rcd:ro -e HSA_ENABLE_DXG_DETECTION=1 -e LD_LIBRARY_PATH=/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/usr/local/cuda/lib64 `
        -v "$($PWD.Path)/.local/poly:/poly:ro" `
        -v "$($PWD.Path)/.local/samples:/samples:ro" `
        -v "$($PWD.Path)/tests/integration/science:/science:ro" `
        --entrypoint bash nvidia/cuda:12.8.1-devel-ubuntu24.04 -ec 'bash /science/run.sh'
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
