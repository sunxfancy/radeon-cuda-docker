# SPDX-License-Identifier: MPL-2.0
param([Parameter(Mandatory)][string]$log,[Parameter(Mandatory)][string]$id)
$ErrorActionPreference='Stop'
$records=@(Select-String -Path $log -Pattern '^BENCH ' | ForEach-Object { $_.Line.Substring(6) | ConvertFrom-Json })
$models=@{pt='resnet18';tf='MobileNetV2';trt='MNIST-784-64-10';resnet50=@('ResNet50','ResNet50-graph');trt18='ResNet18-TRT'}
$names=@($models[$id])
if (!$models.ContainsKey($id) -or $records.Count -ne $names.Count) {throw "Unexpected measurements for $id"}
$expectedGPU=if ($env:RCD_EXPECT_GPU) {$env:RCD_EXPECT_GPU} else {'R9700'}
if (!(Select-String -Quiet -Path $log -SimpleMatch $expectedGPU)) {throw 'Missing device evidence'}
$batch=if($id -eq 'trt'){16}else{1}
for ($i=0;$i -lt $names.Count;$i++) {
    $result=$records[$i]
    if ($result.model -cne $names[$i] -or $result.batch -ne $batch -or
        $result.warmup -lt 5 -or $result.iterations -lt 20 -or
        $result.samples_ms.Count -ne $result.iterations -or
        ($result.samples_ms | Where-Object {$_ -le 0 -or ![double]::IsFinite($_)} | Measure-Object).Count) {
        throw 'Invalid benchmark record'
    }
    if ($id -eq 'trt') {
        if (!(Select-String -Quiet -Path $log -Pattern '^test [(]10000, 10[)] accuracy .*top1 differences 0$')) {throw 'Incomplete MNIST evaluation'}
    } elseif ($result.top1[0] -ne 258) {throw 'Unexpected image class'}
    $result | Select-Object model,version,batch,p50_ms,p95_ms,images_s,max_error
}
