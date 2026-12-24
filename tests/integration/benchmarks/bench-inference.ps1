# SPDX-License-Identifier: MPL-2.0
param([ValidateSet('pt','tf','trt','resnet50','trt18')][string[]]$Cases=@('pt','tf','trt'))
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$failed=@()
foreach ($id in $Cases) {
    $log="$PSScriptRoot/../../../.local/bench-$id.log"
    try {
        switch ($id) {
            pt { & "$PSScriptRoot/../torch.ps1" -MeasureInference -Hook -Blas -Dnn -Op resnet18 *> $log }
            tf { & "$PSScriptRoot/../torch.ps1" -MeasureInference -TFRoot -Hook -Blas -Graph -Op tensorflow -ImageNet MobileNetV2 *> $log }
            resnet50 { & "$PSScriptRoot/../torch.ps1" -CompareGraph -MeasureInference -TFRoot -Hook -Blas -Graph -Op tensorflow -ImageNet ResNet50 *> $log }
            trt18 { & "$PSScriptRoot/../tensorrt/test-trt-build.ps1" -ResNet18 *> $log }
            trt { & "$PSScriptRoot/../tensorrt/test-trt-build.ps1" -Mnist *> $log }
        }
        if ($LASTEXITCODE) {throw "exit $LASTEXITCODE"}
        & "$PSScriptRoot/check-benchmark.ps1" -log $log -id $id
    } catch {
        Write-Warning "$id failed, see $log. $_"
        $failed+=$id
    }
}
if ($failed.Count) {throw "Failed benchmarks $failed"}
