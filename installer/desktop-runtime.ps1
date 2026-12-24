# SPDX-License-Identifier: MPL-2.0
# Runs under Windows PowerShell 5.1 at logon, or dot-sourced by the installer.
param([string]$DockerCli)

function Sync-DesktopRuntime([switch]$Remove) {
    $exe='/var/lib/docker/radeon-cuda/runtime'
    $scriptPath='/mnt/host/'+$PSScriptRoot.Substring(0,1).ToLower()+$PSScriptRoot.Substring(2).Replace('\','/')+'/reload-docker.sh'
    if (!$Remove) {
        wsl.exe -d docker-desktop -e sh -c 'test -x /proc/$(pidof dockerd)/root/var/lib/docker/radeon-cuda/runtime'
        if ($LASTEXITCODE) {throw 'Runtime missing. Run a full installation.'}
    }
    $raw=wsl.exe -d docker-desktop -e sh $scriptPath read
    if ($LASTEXITCODE) {throw 'Cannot read live Docker configuration'}
    $bytes=[Convert]::FromBase64String(($raw -join ''))
    $sha=[Security.Cryptography.SHA256]::Create()
    try {$hash=[BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-','').ToLowerInvariant()}
    finally {$sha.Dispose()}
    $active=[Text.Encoding]::UTF8.GetString($bytes) | ConvertFrom-Json
    if (!$active.runtimes) {$active | Add-Member runtimes ([pscustomobject]@{})}
    $current=$active.runtimes.'radeon-cuda'
    if ($current -and $current.path -cne $exe) {throw 'Different live runtime already registered'}
    if ($Remove) {
        if (!$current) {return}
        $active.runtimes.PSObject.Properties.Remove('radeon-cuda')
    } elseif (!$current) {
        $active.runtimes | Add-Member 'radeon-cuda' ([pscustomobject]@{path=$exe})
    }
    $data=[Text.Encoding]::UTF8.GetBytes(($active|ConvertTo-Json -Depth 100))
    [Convert]::ToBase64String($data) | wsl.exe -d docker-desktop -e sh $scriptPath apply $hash
    if ($LASTEXITCODE) {throw 'Docker Desktop live configuration failed'}
}

if (!$DockerCli) {return}
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
while ($true) {
    try {
        if (!(Get-Process -Name com.docker.backend -ErrorAction SilentlyContinue)) {continue}
        $config=Get-Content -Raw "$HOME/.docker/daemon.json" | ConvertFrom-Json
        if ($config.runtimes.'radeon-cuda'.path -cne '/var/lib/docker/radeon-cuda/runtime') {continue}
        $endpoint=& $DockerCli context inspect desktop-linux --format '{{.Endpoints.docker.Host}}'
        if ($endpoint -ne 'npipe:////./pipe/dockerDesktopLinuxEngine') {continue}
        $names=& $DockerCli --context desktop-linux info --format '{{range $key, $value := .Runtimes}}{{$key}} {{end}}'
        if ($LASTEXITCODE) {continue}
        if ($names.Split(' ') -notcontains 'radeon-cuda') {
            Sync-DesktopRuntime
            continue
        }
        # Wake on disconnect. Bound the child lifetime if Task Scheduler stops this script.
        & $DockerCli --context desktop-linux events --until 60s --filter type=daemon --format '{{.Action}}' | Out-Null
    } catch {
        "$(Get-Date -Format s) $($_.Exception.Message)" | Set-Content "$PSScriptRoot/last-error.txt"
    } finally {Start-Sleep -Seconds 5}
}
