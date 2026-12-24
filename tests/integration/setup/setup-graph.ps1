# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    # Only use graph declarations from the pinned runtime image. No CUDA
    # runtime calls are compiled here, only the two opaque host ABI types.
    New-Item -ItemType Directory -Force .local/dnnheaders | Out-Null
    $inc=(Resolve-Path .local/dnnheaders).Path
    docker run --rm --network none -v "${inc}:/inc" pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime bash -ec 'cd /opt/conda/lib/python3.11/site-packages/nvidia/cudnn/include; cp cudnn_graph.h cudnn_version.h /inc'
    if($LASTEXITCODE){throw 'Missing cuDNN headers'}
    'typedef struct CUstream_st *cudaStream_t;'|Set-Content .local/dnnheaders/cuda_runtime_api.h
    'typedef int libraryPropertyType;'|Set-Content .local/dnnheaders/library_types.h
    $version=(wsl -d Ubuntu -- g++ -dumpversion).Trim().Split('.')[0]
    if($version -notmatch '^[0-9]+$'){throw 'g++ not found'}
    wsl -d Ubuntu -- tar -C /usr/include -cf .local/graph-std.tar "c++/$version" "x86_64-linux-gnu/c++/$version"
    if ($LASTEXITCODE){throw 'C++ header staging failed'}
    $archive=(Resolve-Path .local/graph-std.tar).Path
    docker run --rm --network none -v "${archive}:/headers.tar:ro" -v rcd-graph-std:/std pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime tar -C /std -xf /headers.tar
    if ($LASTEXITCODE){throw 'C++ header extraction failed'}
    $file='.local/hip-dev-721.deb'
    $hash='5fb031d567f08f11a489a9c7dfbad401928d71828f41e2768fa24d3afe41892d'
    if (!(Test-Path $file) -or (Get-FileHash $file).Hash -ne $hash) {
        curl.exe -fsSL --retry 3 https://repo.radeon.com/rocm/apt/7.2.1/pool/main/h/hip-dev/hip-dev_7.2.53211.70201-81~24.04_amd64.deb -o $file
        if ($LASTEXITCODE -or (Get-FileHash $file).Hash -ne $hash) {throw 'hip-dev check failed'}
    }
    docker run --rm --network none -v "$((Resolve-Path $file).Path):/hip.deb:ro" -v rcd-graph-std:/std nvidia/cuda:12.8.1-base-ubuntu24.04 dpkg-deb -x /hip.deb /std
    if ($LASTEXITCODE){throw 'hip-dev extraction failed'}
    New-Item -ItemType Directory -Force .local/hook | Out-Null
    & "$PSScriptRoot/build-hook.ps1" -Target graph
    Copy-Item build/hook-addons/lib/graph.so .local/graph-next.so -Force
    Move-Item -Force .local/graph-next.so .local/hook/graph.so
    Set-Content .local/graph-std-version $version
} finally { Pop-Location }
