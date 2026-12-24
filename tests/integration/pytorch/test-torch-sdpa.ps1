# SPDX-License-Identifier: MPL-2.0
param([switch]$CheckExisting,[switch]$RuntimeLogs,[switch]$Torch291)
if (($RuntimeLogs -or $Torch291) -and !$CheckExisting) {throw 'Use -CheckExisting for OCI logs'}
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    foreach ($precision in 'fp16','bf16') {
        $log=if ($Torch291) {".local/291-$precision.log"} elseif ($RuntimeLogs) {".local/oci-$precision.log"} else {".local/auto-$precision.log"}
        if (!$CheckExisting) {
            pwsh -NoProfile -File tests/integration/torch.ps1 -Hook -Graph -Blas -TorchSDPA -QuietDnn -Op qbench -Bench "$precision-default" *> $log
            if ($LASTEXITCODE) {throw "Failed $precision. See $log"}
        }
        $lines=Get-Content -LiteralPath $log
        if ($lines -notcontains 'QBENCH PASS default' -or $lines -notcontains 'Native totals 672 48') {
            throw "Incomplete default dispatch run in $log"
        }
        # Verify each cached generation independently. The 30-token prompt
        # yields token one, then each step appends one KV entry per layer.
        $step=0
        $generations=0
        foreach ($line in $lines) {
            if ($line -match '^\[sdpa\]') {
                $index=[math]::Floor($step/24)
                $q=if ($index -eq 0) {30} else {1}
                $mask=[int]($index -eq 0)
                $expected="[sdpa] AOTriton forward $precision B=1 H=14 S=$q KV=$(30+$index) D=64 causal=$mask"
                if ($line -ne $expected) {throw "Unexpected launch $step in $log -- $line"}
                $step++
            }
            if ($line -eq 'Native SDPA generate (192, 0)') {
                if ($step -ne 192) {throw "Missing cached attention calls in $log"}
                $step=0
                $generations++
                if ($generations -eq 2) {break}
            }
        }
        if ($generations -ne 2) {throw "Missing cached generations in $log"}
        Write-Output "$precision PASS (two cached generations, 24 layers per step)"
    }
} finally {Pop-Location}
