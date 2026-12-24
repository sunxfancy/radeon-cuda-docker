# SPDX-License-Identifier: MPL-2.0

<#
.SYNOPSIS
Prove that real PyTorch workloads reach the native Rust worker on the R9700.
.DESCRIPTION
Use this after changing the hook or a lowering needed by a model. Small
standalone kernels cannot establish that PyTorch selects the expected
Fatbin entry or that Transformers generation still agrees with the CPU.
Each probe starts with an empty cache and checks the GPU, native worker,
fresh Rust conversions and result markers. Fallback is a failure.
Requires PowerShell 7, the prepared WSL2 Docker runtime, PyTorch image,
BLAS and staged Linux hook. Qwen also requires the local model and tokenizer.
Per-probe logs remain under .local/lift-check-<id> for diagnosis.
.PARAMETER Suite
Choose operators for the 17 groups, qwen for native generation or all for both.
.PARAMETER HookRoot
Use a separately staged hook to validate a candidate without replacing the default.
.PARAMETER Question
Optional generation prompt. If omitted the Qwen probe chooses its default.
.PARAMETER NewTokens
Maximum token budget for Qwen, from 1 to 128.
.EXAMPLE
./tests/integration/pytorch/verify-torch.ps1 -Suite operators
.EXAMPLE
./tests/integration/pytorch/verify-torch.ps1 -Suite qwen -NewTokens 32 -Question "Count from one to ten."
#>
[CmdletBinding()]
param(
    [string]$HookRoot="$PSScriptRoot/../../../.local/hook",
    [ValidateRange(1,128)][int]$NewTokens=16,
    [string]$Question='',
    [ValidateSet('all','operators','qwen')][string]$Suite='all'
)
$ErrorActionPreference='Stop'
$HookRoot=(Resolve-Path -LiteralPath $HookRoot).Path
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$out=New-Item -ItemType Directory -Path "$root/.local/lift-check-$([guid]::NewGuid().ToString('N'))"
Write-Output "Logs $($out.FullName)"
$ops=@()
if ($Suite -ne 'qwen') {
    $ops+=@('cast','compare','index','triu','warp','rms','cat','pos','argmax','silu',
        'softmax','rope','padding','isin','stop','kv','trig')
}
if ($Suite -ne 'operators') { $ops+='qwen-native' }
foreach ($op in $ops) {
    $log=Join-Path $out.FullName "$op.log"
    $params=@('-NoProfile','-File',"$root/tests/integration/torch.ps1",'-Hook','-Blas',
        '-Op',$op,'-Lifter','rust','-ValidationHook',$HookRoot)
    if ($op -eq 'qwen-native') {
        $params+=@('-NewTokens',"$NewTokens")
        if ($Question) { $params+=@('-Question',$Question) }
    }
    & pwsh @params *> $log
    $exitCode=$LASTEXITCODE
    $lines=Get-Content -LiteralPath $log
    $lifts=@($lines -match '^\[rcd\] lift rust$').Count
    $bad=$lines -match 'lift nbas|rust fallback|Traceback'
    $pattern=switch($op){
        'qwen-native' {'^Native generate PASS'}
        'trig' {'^sin PASS'}
        default {"^$op PASS"}
    }
    if ($exitCode -ne 0 -or $bad -or !$lifts -or !($lines -match '^\[rcd\] worker native$') -or !($lines -match $pattern) -or
        !($lines -match ("device .*" + [regex]::Escape(($env:RCD_EXPECT_GPU ?? 'R9700'))))) { throw "Validation failed for $op. See $log" }
    if ($op -eq 'qwen-native') {
        $lines -match '^Question |^CPU reference |^GPU tokens |^Native generate PASS'
    }
    Write-Output "$op PASS ($lifts Rust conversions)"
}
