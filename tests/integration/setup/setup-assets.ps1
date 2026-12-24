# SPDX-License-Identifier: MPL-2.0
#requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('mnist','vision','imagenet')][string]$Set,
    [switch]$Offline
)
$ErrorActionPreference='Stop'
$folder=if ($Set -eq 'mnist') {'mnist'} else {'vision'}
$dir=Join-Path $PSScriptRoot "../../../.local/$folder"
New-Item -ItemType Directory -Force $dir | Out-Null

function Get-VerifiedAsset([string]$Url, [string]$Hash) {
    $name=($Url -split '/')[-1]
    $path=Join-Path $dir $name
    if (!(Test-Path -LiteralPath $path)) {
        if ($Offline) {throw "Missing offline asset $name"}
        $part="$path.$([guid]::NewGuid().ToString('N')).part"
        try {
            curl.exe -fsSL --retry 3 $Url -o $part
            if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $part).Hash -ne $Hash) {
                throw "Asset download or verification failed for $name"
            }
            Move-Item -LiteralPath $part -Destination $path
        } finally {
            if (Test-Path -LiteralPath $part) {Remove-Item -LiteralPath $part}
        }
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $Hash) {throw "Checksum mismatch for $path"}
    Write-Host "Verified $name"
}

if ($Set -eq 'mnist') {
    $files=@{
        't10k-images-idx3-ubyte.gz' = '8D422C7B0A1C1C79245A5BCF07FE86E33EEAFEE792B84584AEC276F5A2DBC4E6'
        't10k-labels-idx1-ubyte.gz' = 'F7AE60F92E00EC6DEBD23A6088C31DBD2371ECA3FFA0DEFAEFB259924204AEC6'
        'train-images-idx3-ubyte.gz' = '440FCABF73CC546FA21475E81EA370265605F56BE210A4024D2CA8F203523609'
        'train-labels-idx1-ubyte.gz' = '3552534A0A558BBED6AED32B30C495CCA23D567EC52CAC8BE1A0730E8010255C'
    }
    foreach ($name in $files.Keys) {
        Get-VerifiedAsset "https://ossci-datasets.s3.amazonaws.com/mnist/$name" $files[$name]
    }
    return
}

Get-VerifiedAsset 'https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg' 'F3F87BB8AB3C26C7ECFD3AC60421D7F32B0503D1D6C5BAF8BAC42ED93D86351A'
if ($Set -eq 'vision') {
    $files=@{
        'mobilenet_v2-7ebf99e0.pth'='7EBF99E03E254B273379B23EDCA7EC0DA9F48273B23A332B93C1C99D49E86E8F'
        'resnet18-f37072fd.pth'='F37072FD47E89C5E827621C5BAFFA7500819F7896BBACEC160B1A16C560E07EC'
        'squeezenet1_1-b8a52dc0.pth'='B8A52DC049B60E4B6AB68AD0DF457362AFAB8B6304B2FEBDC1650A5DAB4D7E7B'
    }
    foreach ($name in $files.Keys) {
        Get-VerifiedAsset "https://download.pytorch.org/models/$name" $files[$name]
    }
    return
}

$options=if ($Offline) {@('--pull=never','--network=none')} else {@()}
foreach ($name in 'MobileNetV2','EfficientNetB0','ResNet50') {
    docker run --rm @options -v rcd-tf-2181-local:/tf:ro -v rcd-keras-models:/keras -e KERAS_HOME=/keras -e PYTHONPATH=/tf -e TF_CPP_MIN_LOG_LEVEL=3 pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime python -u -c "import tensorflow as tf; m=tf.keras.applications.$name(weights='imagenet');print('READY',m.name)"
    if ($LASTEXITCODE) {throw "Cannot load ImageNet weights for $name"}
}
