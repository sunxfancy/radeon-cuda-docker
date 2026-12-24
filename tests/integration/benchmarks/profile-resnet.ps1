# SPDX-License-Identifier: MPL-2.0
param([string]$NativePython,[switch]$Matrix,[switch]$TensorFlow)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
function Show-ProfileRecord([string]$label,[string]$path,[string]$id) {
    Write-Output $label
    & "$PSScriptRoot/check-benchmark.ps1" -log $path -id $id
    if ($id -eq 'pt') {
        if (!(Select-String '^PASS alternate inputs on two streams' -Path $path -Quiet)) {throw "Stream check missing in $path"}
        (Select-String '^HOST_MS' -Path $path).Line
    }
}
if ($NativePython) {
    $log="$root/.local/profile-native.log"
    & $NativePython "$PSScriptRoot/../pytorch/torch_vision.py" resnet18 --native "$root/.local/vision" --profile *> $log
    if ($LASTEXITCODE) {throw "See $log"}
    Show-ProfileRecord native $log pt
}
$modes=if($Matrix){'baseline','quiet','async','both','reuse'}else{'both','reuse'}
foreach($mode in $modes){
    $flags=@{QuietDnn=$mode -in 'quiet','both','reuse';AsyncLaunch=$mode -in 'async','both','reuse';NoMiReuse=$mode -ne 'reuse'}
    $log="$root/.local/profile-ab-$mode.log"
    & "$PSScriptRoot/../torch.ps1" -MeasureInference -LayerProfile -Hook -Blas -Dnn -Op resnet18 @flags *> $log
    if ($LASTEXITCODE) {throw "See $log"}
    Show-ProfileRecord $mode $log pt
}
if ($TensorFlow) {
    foreach($disable in $true,$false){
        $label=if($disable){'tf-control'}else{'tf-reuse'}
        $log="$root/.local/profile-$label.log"
        & "$PSScriptRoot/../torch.ps1" -QuietDnn -AsyncLaunch -NoMiReuse:$disable -CompareGraph -MeasureInference -TFRoot -Hook -Blas -Graph -Op tensorflow -ImageNet ResNet50 *> $log
        if ($LASTEXITCODE) {throw "See $log"}
        Show-ProfileRecord $label $log resnet50
    }
}
