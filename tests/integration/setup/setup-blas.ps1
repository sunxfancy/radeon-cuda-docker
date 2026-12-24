# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    $mounts=@()
    foreach ($pkg in @(
        @('r/roctracer/roctracer_4.1.70201.70201-81~24.04_amd64.deb','6f56da97a3b09abbe2677eeb6a9b9fbadbe480c9cc9a285445125e2372ab5c36'),
        @('r/rocblas/rocblas_5.2.0.70201-81~24.04_amd64.deb','ddbbe57ea95101038bede7de0eb9bdb57012bcea105bf5353217d7e01145573c'),
        @('h/hipblaslt/hipblaslt_1.2.2.70201-81~24.04_amd64.deb','0d3d18b0e520e1021c8bb303ee4447608f49ab291d327872bef242ab87279b6b')
    )) {
        $file='.local/'+($pkg[0].Split('/')[-1])
        if (!(Test-Path $file) -or (Get-FileHash $file).Hash -ne $pkg[1]) {
            curl.exe -fsSL --retry 3 -C - "https://repo.radeon.com/rocm/apt/7.2.1/pool/main/$($pkg[0])" -o $file
            if ($LASTEXITCODE -or (Get-FileHash $file).Hash -ne $pkg[1]) { throw "Download failed $file" }
        }
        $path=(Resolve-Path $file).Path
        $pkgName=$pkg[0].Split('/')[1]
        $mounts+=@('-v',"${path}:/packages/${pkgName}.deb:ro")
    }
    $stage=@"
set -eu
dpkg-deb -x /packages/roctracer.deb /stage
dpkg-deb -x /packages/rocblas.deb /stage
dpkg-deb -x /packages/hipblaslt.deb /stage
cd /stage/opt/rocm-7.2.1/lib
ln -sf librocblas.so.5 librocblas.so
ln -sf libhipblaslt.so.1 libhipblaslt.so
test -f librocblas.so && test -f libhipblaslt.so || exit 1
"@
    docker run --rm --network=none @mounts -v rcd-blas-721:/stage nvidia/cuda:12.8.1-base-ubuntu24.04 bash -ec ($stage.Replace("`r",''))
    if ($LASTEXITCODE) { throw 'BLAS staging failed' }
} finally { Pop-Location }
