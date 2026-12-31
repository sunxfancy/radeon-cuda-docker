# SPDX-License-Identifier: MPL-2.0
# Exercise the release entry point up to its platform/WSL check.
$entry = [scriptblock]::Create((Get-Content -Raw "$PSScriptRoot/install-radeon-cuda.ps1.in"))
function wsl.exe { throw 'Reached WSL check' }
$valid = if ($IsWindows) { 'Reached WSL check' } else { 'Use the Linux installer on Linux.' }
function Assert-Mode([hashtable]$Options, [string]$Expected) {
    try { & $entry @Options } catch {
        if ($_.Exception.Message -eq $Expected) { return }
        throw
    }
    throw 'Installer unexpectedly passed the host check'
}
Assert-Mode @{} $valid
Assert-Mode @{Check=$true; OnDemand=$true} 'Choose one mode.'
foreach ($mode in 'OnDemand','Check','Unregister','RepairRegistration') {
    Assert-Mode @{$mode=$true} $valid
}
Assert-Mode @{Check=$true; RepairRegistration=$true} 'Choose one mode.'
