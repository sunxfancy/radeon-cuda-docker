# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot/../../.."
try {
$files = @{
    'astra_toolbox-2.6.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' = '7B693CE869719D37D72E1AEC1CA6796E184A3627C007693D6B9624571CB2E838'
    'cmake-4.5.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl' = '5E0D6B0A0E2A1FEEF1D9E6D5B902CC50778ADFFD5F1B0117981A50DA08CB01CB'
    'lammps.tar.gz' = '38D7AB508433F33A53E11F0502AA0253945CE45D5595BAF69665961C0A76DA26'
    'numpy-2.6.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' = '9C1737987E8EC612B39A357447E3A6A4D5DBB385B05AA234EA913B2DACD3ECF4'
    'openmm_cuda_12-8.6.1-py3-none-manylinux_2_34_x86_64.whl' = '7338C20F052BFF983DA8715A740B8191502283CBC7020382C1C60B4C572B7DA8'
    'openmm-8.6.1-cp312-cp312-manylinux_2_34_x86_64.whl' = 'C198FA3A0CB236AB2E8C6405B59EE8ACC4FFB6B1A54D001E29C4AFB8419E959B'
    'scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' = 'F55FA87B6C612ECD6B058F167C53231B1D14E412EFE361D3D6E38B3631C73218'
}
New-Item -ItemType Directory -Force .local/apps | Out-Null
foreach ($name in $files.Keys) {
    $path = ".local/apps/$name"
    if (!(Test-Path $path)) {
        $url = 'https://codeload.github.com/lammps/lammps/tar.gz/refs/tags/stable_22Jul2025'
        if ($name.EndsWith('.whl')) {
            $package, $version = $name.Split('-')[0,1]
            $data = Invoke-RestMethod "https://pypi.org/pypi/$package/$version/json"
            $url = ($data.urls | Where-Object filename -eq $name).url
        }
        Invoke-WebRequest $url -OutFile $path
    }
    if ((Get-FileHash $path).Hash -ne $files[$name]) { throw "Check download $path" }
}
if (!(Test-Path .local/apps/lmp)) {
    docker run --rm --network none -v "$($PWD.Path)/.local/apps:/apps" `
        --entrypoint bash nvcr.io/nvidia/tritonserver:24.12-py3 -ec 'cd /tmp
python3 -m zipfile -e /apps/cmake*.whl .
chmod +x cmake/data/bin/*
tar xzf /apps/lammps.tar.gz
cmake/data/bin/cmake -S lammps-*/cmake -B build -D CMAKE_POLICY_VERSION_MINIMUM=3.5 -D BUILD_MPI=off -D BUILD_OMP=off -D PKG_GPU=on -D GPU_API=cuda -D GPU_ARCH=compute_80 -D CUDA_BUILD_MULTIARCH=off -D CMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -D CMAKE_EXE_LINKER_FLAGS=-L/usr/local/cuda/lib64/stubs > /apps/config.log
make -C build -j10 lmp > /apps/build.log 2>&1
cp build/lmp /apps/'
    if ($LASTEXITCODE) { throw 'LAMMPS build failed. See .local/apps/build.log' }
}
foreach ($volume in 'rcd-wsl-721-zluda-caa2cea','rcd-math-721','rcd-blas-721') {
    docker volume inspect $volume | Out-Null
    if ($LASTEXITCODE) { throw "Missing $volume" }
}
# Pair the software texture descriptor ABI with the worker from this checkout.
wsl -e bash -ec 'export PATH="$HOME/.cargo/bin:$PATH"
target="$HOME/.cache/rcd/astra-cargo"
cargo build --locked --manifest-path lift/Cargo.toml --target-dir "$target"
cargo build --locked --manifest-path runtime/Cargo.toml --target-dir "$target" --features bundled
cp "$target/debug/rcd-het" "$target/debug/radeon-cuda-runtime" .local/apps/'
if ($LASTEXITCODE) { throw 'Build the Linux worker with Cargo in WSL' }
docker run --rm --network none -v "$($PWD.Path)/.local/apps:/apps" `
    --entrypoint bash nvidia/cuda:12.8.1-devel-ubuntu24.04 -ec 'tar -C /usr/local/cuda/include -chf /apps/headers.tar .'
if ($LASTEXITCODE) { throw 'CUDA header staging failed' }
docker run --rm --network none -v "$($PWD.Path)/.local/apps:/apps" -v "$($PWD.Path)/hook:/src:ro" `
    --entrypoint bash nvcr.io/nvidia/tritonserver:24.12-py3 -ec 'cd /tmp
python3 -m zipfile -e /apps/cmake*.whl .
chmod +x cmake/data/bin/*
mkdir include
tar -xf /apps/headers.tar -C include
cmake/data/bin/cmake -S /src -B build -DRCD_CUDA_INCLUDE=/tmp/include
make -C build -j8 driver software_texture
cp -r build/lib /apps/'
if ($LASTEXITCODE) { throw 'ASTRA hook build failed' }
docker run --rm --network none --device=/dev/dxg `
    --tmpfs /rcdcache:size=512m `
    -v "$($PWD.Path)/.local/apps/rcd-het:/hook/bin/rcd-het:ro" `
    -v "$($PWD.Path)/tests/integration/cuda/texture_apps.py:/texture_apps.py:ro" `
    -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro `
    -v rcd-wsl-721-zluda-caa2cea:/rcd:ro -e HSA_ENABLE_DXG_DETECTION=1 `
    -v rcd-math-721:/math:ro `
    -v rcd-blas-721:/blas:ro -e LD_LIBRARY_PATH=/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/usr/local/cuda/lib64 `
    -v "$($PWD.Path)/.local/apps:/apps:ro" `
    -v "$($PWD.Path)/tests/integration/science:/science:ro" `
    --entrypoint bash nvcr.io/nvidia/tritonserver:24.12-py3 -ec 'bash /science/apps.sh'
exit $LASTEXITCODE
} finally {
    Pop-Location
}
