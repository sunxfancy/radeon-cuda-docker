# SPDX-License-Identifier: MPL-2.0
param([switch]$IncludeBenchmarks)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../.."
try {
    python -m unittest discover
    if ($LASTEXITCODE) {throw 'Unit regression'}
    foreach ($case in 'audit','math','graph','learning','tensorflow','aotriton') {
        $log=".local/verify-$case.log"
        if ($case -eq 'tensorflow') {
            & "$PSScriptRoot/torch.ps1" -Hook -Graph -Blas -Op tensorflow *> $log
        } elseif ($case -ne 'audit') {
            & "$PSScriptRoot/test.ps1" -Suite $case *> $log
        } else {
            & "$PSScriptRoot/$case.ps1" *> $log
        }
        if ($LASTEXITCODE) {throw "See $log"}
        $passed=@(Select-String -Path $log -CaseSensitive -Pattern '(^PASS | PASS\b)' | ForEach-Object Line)
        if (!$passed.Count -or ($case -eq 'tensorflow' -and $passed.Count -ne 2)) {throw "Missing evidence in $log"}
        $passed
    }
    if ($IncludeBenchmarks) {
        & "$PSScriptRoot/benchmarks/bench-inference.ps1" -Cases pt,tf,trt,resnet50,trt18
        & "$PSScriptRoot/test.ps1" -Suite qbench
    }
} finally {Pop-Location}
