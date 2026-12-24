# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
$mounts=@()
foreach ($pkg in @(
    @('r/rocrand/rocrand_4.2.0.70201-81~24.04_amd64.deb','rocrand','e818b30ca3e6b6518810b904910fa7fbb8d15d55bd2d88a2d597287d9f554f39'),
    @('m/miopen-hip/miopen-hip_3.5.1.70201-81~24.04_amd64.deb','miopen','b0b23199dc24f3a51fa09b1ccf647609ce636bace89afa206f6143bd4b69baa5')
)) {
    $file="$PSScriptRoot/../../../.local/$($pkg[1]).deb"
    if (!(Test-Path $file) -or (Get-FileHash $file).Hash -ne $pkg[2]) {
        curl.exe -fsSL --retry 3 "https://repo.radeon.com/rocm/apt/7.2.1/pool/main/$($pkg[0])" -o $file
        if ($LASTEXITCODE -or (Get-FileHash $file).Hash -ne $pkg[2]) { throw "Download failed $file" }
    }
    $mounts+=@('-v',"$((Resolve-Path $file).Path):/$($pkg[1]).deb:ro")
}
docker run --rm --network=none @mounts -v rcd-dnn-721:/stage nvidia/cuda:12.8.1-base-ubuntu24.04 bash -ec 'dpkg-deb -x /rocrand.deb /stage; dpkg-deb -x /miopen.deb /stage; test -f /stage/opt/rocm-7.2.1/lib/libMIOpen.so.1'
if ($LASTEXITCODE) {throw 'MIOpen staging failed'}
Push-Location "$PSScriptRoot/../../.."
try {
    New-Item -ItemType Directory -Force .local/hook | Out-Null
    & "$PSScriptRoot/build-hook.ps1" -Target dnn
    Copy-Item build/hook-addons/lib/dnn.so .local/hook/ -Force
} finally { Pop-Location }
