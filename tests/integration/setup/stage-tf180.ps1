# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
$dir=(Resolve-Path "$PSScriptRoot/../../../.local").Path
docker manifest inspect tensorflow/tensorflow:2.18.0-gpu | Set-Content "$dir/tf180.json" -Encoding utf8
if ($LASTEXITCODE) { throw 'Manifest unavailable' }
Push-Location $dir
try {
    python "$PSScriptRoot/../../../tools/packages/fetch_tf180.py"
    if ($LASTEXITCODE) { throw 'Layer download failed' }
} finally { Pop-Location }
$m=Get-content "$dir/tf180.json" -Raw|ConvertFrom-Json
if ($m.config.digest -ne 'sha256:df6d9691dd542a21b3e0b6e9f385c7d59b72da7544ad33e3e3d3468f1a4da864' -or $m.layers.Count -ne 18){throw 'Unexpected image'}
$vol='rcd-tf180-official-df6d9691'
for($i=0;$i -lt $m.layers.Count;$i++){
    $path="$dir/layer-$i.gz"
    $item=$m.layers[$i]
    if(!(Test-Path -LiteralPath $path) -or (Get-FileHash -LiteralPath $path).Hash -ne $item.digest.Substring(7)){throw "Invalid layer $i"}
}
docker volume create $vol |Out-Null
for($i=0;$i -lt $m.layers.Count;$i++){
    $path="$dir/layer-$i.gz"
    docker run --rm --network none -v "${vol}:/rootfs" -v "${path}:/image-layer.gz:ro" nvidia/cuda:12.8.1-base-ubuntu24.04 bash -ec 'cd /rootfs; tar -xzvf /image-layer.gz --numeric-owner >/tmp/names; grep -E "(^|/)\.wh\." /tmp/names || true'
    if ($LASTEXITCODE){throw "Layer $i failed"}
    Write-Output "Extracted $i"
    if($i -eq 9){Remove-Item -LiteralPath $path}
}
docker run --rm --network none -v "${vol}:/r:ro" nvidia/cuda:12.8.1-base-ubuntu24.04 bash -ec 'ls -l /r/usr/bin/python*;find /r/usr -name "libcudart.so.12" -o -name "libcusolver.so.11" -o -name "libtensorflow_framework.so*" -o -name "libdevice.10.bc"'
