# SPDX-License-Identifier: MPL-2.0
#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Position=0)][string]$Suite,
    [ValidateNotNullOrEmpty()][string[]]$Case,
    [switch]$List,
    [switch]$CheckExisting,
    [switch]$Dnn,
    [switch]$ImageNet
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$groups=[ordered]@{
    math='fft','sparse','blas'
    graph='graph','half','bf16','grad','dag'
    dnn='dnn-strict','dnn','resnet18','squeezenet1_1','mobilenet_v2','whisper'
    learning='train','attention','transformer','sdpa16','sdpabf','amp16','ampbf'
    aotriton='flash','flashbf'
    ssui='whisper','bge','cosy','clip'
    providers='ort','ortnet','trt'
    tensorflow='ops','tf-train','tensorflow-models'
    qbench='fp16-flash','fp16-math','bf16-math','bf16-flash'
}
if ($List) {
    $groups.GetEnumerator() | ForEach-Object { "$($_.Key)  $($_.Value -join ', ')" }
    'tensorflow -ImageNet  MobileNetV2, EfficientNetB0, ResNet50'
    return
}
if (!$groups.Contains($Suite)) {throw 'Specify -Suite. Use -List to see available tests.'}
if ($Dnn -and $Suite -ne 'ssui') {throw '-Dnn applies to ssui only'}
if ($ImageNet -and $Suite -ne 'tensorflow') {throw '-ImageNet applies to tensorflow only'}
$available=$groups[$Suite]
if ($ImageNet) {$available+=@('MobileNetV2','EfficientNetB0','ResNet50')}
$selected=if ($Case) {
    foreach ($id in ($Case -split ',')) {
        if ($id -notin $available) {throw "Unknown $Suite case $id"}
        $available | Where-Object {$_ -eq $id}
    }
} else {$available}
$logs=Join-Path $PSScriptRoot '../../.local'
if (!$CheckExisting) {
    New-Item -ItemType Directory -Force $logs | Out-Null
    if ($Suite -eq 'math') {
        Push-Location "$PSScriptRoot/../.."
        try {
            wsl -d Ubuntu -- g++ -O2 -I.local/sdk/include tests/integration/cuda/math_probe.cpp .local/app/libcudart.so.12 -ldl -o .local/app/math
            if ($LASTEXITCODE) {throw 'Math compilation failed'}
        } finally {Pop-Location}
    }
    if ($Suite -eq 'tensorflow' -and ($selected -contains 'tf-train' -or $selected -contains 'tensorflow-models')) {
        & "$PSScriptRoot/setup/setup-assets.ps1" -Set mnist
    }
}

function Test-CaseEvidence([string]$Name,[string]$Log) {
    $lines=@(Get-Content -LiteralPath $Log)
    if (!$lines.Count) {throw 'Empty log'}
    $errors=$lines -match 'failed to recover|Traceback|device kernel image is invalid|symbol lookup error|MIOpen Error:'
    if ($errors) {throw $errors[0]}
    $label=if ($Name -eq 'dnn-strict') {'dnn'} else {$Name}
    if ($Suite -notin 'math','providers','tensorflow','qbench' -and !($lines -match "^$label PASS$")) {
        throw "Missing $label PASS"
    }
    switch ($Suite) {
        math {
            $checks=@{fft='cuFFT C2C forward and inverse'; sparse='cuSPARSE COO SpMM'; blas=@('cuBLAS pointer modes','cuBLAS SGEMM')}
            foreach ($check in $checks[$Name]) {
                if ($lines -notcontains "PASS $check") {throw "Missing $check"}
            }
        }
        graph {
            if ($Name -in 'graph','half','bf16') {
                $dtype=@{graph=0;half=2;bf16=9}[$Name]
                if (($lines -match "^\[graph\] execute dtype=$dtype status=0").Count -ne 6 -or
                    ($lines -match 'miopenRunSolution\(').Count -lt 6) {throw 'Expected six graph executions with MIOpen'}
            } elseif (!($lines -match '\[graph\] execute')) {throw 'Missing graph execution'}
            elseif ($Name -eq 'grad') {
                foreach ($kind in 10,11,12) {
                    if (($lines -match "nodes=1 kind=$kind\b").Count -ne 12) {throw "Invalid count for kind $kind"}
                }
            } elseif (!($lines -match 'descriptor lifecycle 34/34 metadata PASS')) {throw 'Missing descriptor coverage'}
        }
        dnn {
            if (($lines -match 'GPU adapters') -or !($lines -match 'miopenRunSolution\(')) {throw 'Missing native MIOpen convolution'}
            if ($Name -in 'resnet18','mobilenet_v2' -and !($lines -match 'miopenBatchNormForwardInferenceActivation\(')) {throw 'Missing batch normalization'}
        }
        ssui {
            if (!($lines -match '^device .*ZLUDA')) {throw 'Missing GPU device'}
            if ($Dnn -and $Name -eq 'whisper' -and ($lines -match 'miopenRunSolution\(').Count -lt 2) {throw 'Missing Whisper convolutions'}
        }
        aotriton {
            foreach ($direction in 'forward','backward') {
                $calls=$lines -match "^\[aotriton\] $direction .* 0$"
                if ($calls.Count -ne 12 -or ($calls -match '4, 77, 64').Count -ne 2) {throw "Missing $direction calls"}
            }
        }
        providers {if (!($lines -match '^PASS ')) {throw 'Missing provider result'}}
        tensorflow {
            if ($Name -eq 'tensorflow-models') {
                foreach ($model in 'mlp','autoencoder','cnn') {
                    if (!($lines -match "^PASS $model .*GPU:0 ") -or !($lines -match "^$model samples 10000 ")) {throw "Missing $model GPU evidence"}
                }
                if (($lines -match '\[graph\] execute dtype=0 status=0 nodes=1 kind=10').Count -lt 80) {throw 'Expected 80 or more convolutions'}
            } else {
                $expected=if ($Name -eq 'ops') {14} else {1}
                if (($lines -cmatch '^PASS ').Count -ne $expected) {throw "Expected $expected results"}
            }
        }
        qbench {if (!($lines -match '^QBENCH PASS$')) {throw 'Incomplete Qwen benchmark'}}
    }
}

$failed=@()
foreach ($name in $selected) {
    $options=@{Op=$name; Hook=$true; Blas=$true; Graph=$Suite -notin 'dnn','ssui'}
    $stem=switch ($Suite) {
        math {"math-$name"}
        graph {"g-$name"}
        dnn {$options.Dnn=$true; "check-$name"}
        learning {"learning-$name"}
        ssui {
            if ($name -eq 'whisper') {$options.Dnn=[bool]$Dnn; $options.NoCudnn=!$Dnn}
            "ss-$name"
        }
        aotriton {$options.AOTriton=$true; "$name-aot"}
        qbench {$options.Op='qbench'; $options.AOTriton=$true; $options.Bench=$name; "bench-$name"}
        tensorflow {
            $options.Op='tensorflow'
            switch ($name) {
                ops {$options.TensorFlowOps=$true}
                'tf-train' {$options.TensorFlowTrain=$true}
                'tensorflow-models' {$options.TensorFlowModels=$true}
                default {$options.ImageNet=$name}
            }
            $name
        }
        default {$name}
    }
    $log=Join-Path $logs "$stem.log"
    try {
        if (!$CheckExisting) {
            if ($Suite -eq 'math') {
                & "$PSScriptRoot/run.ps1" -Math -AutoLift -AppBinary "$logs/app/math" nvidia/cuda:12.8.1-base-ubuntu24.04 $name *> $log
            } else {
                & "$PSScriptRoot/torch.ps1" @options *> $log
            }
            if ($LASTEXITCODE) {throw "Container exit $LASTEXITCODE"}
        }
        Test-CaseEvidence $name $log
        Write-Output "$name PASS ($log)"
    } catch {
        Write-Warning "$name failed. $_ See $log"
        $failed+=$name
    }
}
if ($failed.Count) {throw "Failed $Suite cases: $failed"}
if ($Suite -eq 'qbench' -and !$Case) {
    python "$PSScriptRoot/../../tools/summarize_qbench.py"
    if ($LASTEXITCODE) {throw 'Qwen validation failed'}
}
