# SPDX-License-Identifier: MPL-2.0

<#
.SYNOPSIS
Install the radeon-cuda runtime into Docker Desktop on Windows.

.DESCRIPTION
After installation, containers can use the AMD GPU with:
    docker run --rm --runtime=radeon-cuda IMAGE COMMAND

Docker's default runtime is not changed. Run this in PowerShell 7 from an
extracted package or a source checkout on a local Windows drive. The script
detects a package by its package.json. See docs/packages.md for packages and
runtime/README.md for source checkouts.

Requirements:
    - Docker Desktop with the WSL2 engine, Linux containers and the
      desktop-linux context. DOCKER_HOST must not be set.
    - An AMD Radeon GPU. Only the R9700 has been tested.
    - Package: a WSL2 distribution named Ubuntu.
    - Source checkout: built files in .local and the four rcd-* volumes.

What it changes:
    - Copies files to /var/lib/docker/radeon-cuda inside Docker Desktop.
    - Adds the runtime to the running Docker engine and reloads it.
    - Adds the runtime to ~/.docker/daemon.json so that it is kept after a
      restart. The old file is saved next to it as daemon.json.rcd-DATE.bak.

This relies on Docker Desktop internals. If the runtime is missing after an
upgrade or restart, run the script again.

.PARAMETER Check
Check the requirements without changing anything. For an online package,
the dependencies are not downloaded. GPU programs are not tested.

.PARAMETER BinaryOnly
Update only the runtime executable, not the hook or AOTriton files. For
development in a source checkout. Not available in a package.

.PARAMETER Unregister
Remove the runtime from both Docker configurations. Copied files, volumes
and caches are kept. -Uninstall does the same.

.EXAMPLE
./installer/install-radeon-cuda.ps1 -Check

.EXAMPLE
./installer/install-radeon-cuda.ps1

.EXAMPLE
./installer/install-radeon-cuda.ps1 -Unregister
#>

#requires -Version 7.0
[CmdletBinding(DefaultParameterSetName='Install')]
param(
    [Parameter(ParameterSetName='Remove')][Alias('Uninstall')][switch]$Unregister,
    [Parameter(ParameterSetName='Install')][switch]$BinaryOnly,
    [Parameter(ParameterSetName='Probe')][switch]$Check,
    [string]$DepsDir
)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/.."
try {
    if ((docker context show) -ne 'desktop-linux' -or $env:DOCKER_HOST) {throw 'Select the local desktop-linux context first'}
    $exe='/var/lib/docker/radeon-cuda/runtime'
    $file=Join-Path $HOME '.docker/daemon.json'
    $config=if(Test-Path $file){Get-Content -Raw $file|ConvertFrom-Json -AsHashtable}else{@{}}
    if (!$config.Contains('runtimes')) {$config['runtimes']=@{}}
    $existing=$config.runtimes['radeon-cuda']
    if ($existing -and $existing.path -ne $exe) {throw 'Another runtime owns radeon-cuda'}
    # Docker Desktop's own distribution mounts Windows drives under /mnt/host.
    $repo='/mnt/host/'+$PWD.Drive.Name.ToLower()+$PWD.Path.Substring(2).Replace('\','/')
    if ($Unregister) {
        $config.runtimes.Remove('radeon-cuda')
        if (!$config.runtimes.Count) {$config.Remove('runtimes')}
    } else {
        $gpu = @(Get-CimInstance Win32_VideoController | Where-Object Name -Match 'AMD.*Radeon')
        if (!$gpu) {throw 'No AMD Radeon GPU detected'}
        foreach ($device in $gpu) {Write-Host "GPU $($device.Name), driver $($device.DriverVersion)"}
        if (!($gpu.Name -match 'R9700')) {Write-Warning 'Only the R9700 has been tested.'}
        $packaged=Test-Path package.json
        $cpu=if ($packaged) {(Get-Content -Raw package.json|ConvertFrom-Json).cpu} else {'x86_64'}
        $engineCpu=wsl -d docker-desktop -e uname -m
        if ($LASTEXITCODE -or $engineCpu -ne $cpu) {throw "Expected Docker Desktop WSL2 $cpu"}
        wsl -d docker-desktop -e sh -c 'test -c /dev/dxg && test -x /proc/$(pidof dockerd)/root/usr/bin/runc'
        if ($LASTEXITCODE) {throw 'Expected /dev/dxg and runc'}
        if ($DepsDir -and !$packaged) {throw 'DepsDir requires an installation package'}
        if ($packaged) {
            $depArgs=@()
            if ($DepsDir) {
                if (!$DepsDir.StartsWith('/')) {throw 'Use an absolute Linux path in the Ubuntu WSL distribution'}
                $depArgs=@('--deps-dir',$DepsDir)
            }
            # Package: Ubuntu verifies and unpacks it, then Docker Desktop receives one tar file.
            if ($BinaryOnly) {throw 'BinaryOnly is for source checkouts'}
            if ($Check) {
                wsl -d Ubuntu -e python3 -B installer/prepare.py wsl2 --check @depArgs
                if ($LASTEXITCODE) {throw 'Package check failed'}
                return
            }
            $archive="bundle-$([guid]::NewGuid()).tar.gz"
            try {
                wsl -d Ubuntu -e python3 -B installer/prepare.py wsl2 --archive $archive @depArgs
                if ($LASTEXITCODE) {throw 'Dependency staging failed'}
                wsl -d docker-desktop -e sh "$repo/installer/deploy-runtime.sh" "$repo" package $archive
                if ($LASTEXITCODE) {throw 'Deployment failed'}
            } finally {
                if (Test-Path $archive) {Remove-Item -LiteralPath $archive}
            }
        } else {
            # Source checkout: all files and volumes must already exist.
            $files=@('oci-target/x86_64-unknown-linux-musl/release/radeon-cuda-runtime')
            if (!$BinaryOnly) {
                $files+=@('hook/libcuda.so.1','hook/register.so','hook/version','hook/bin/rcd-het',
                    'hook/bin/cuobjdump','hook/bin/nvdisasm','hook/bin/ptxas','hook/graph.so',
                    'hook/dnn.so','aotriton/lib/flash.so')
            }
            foreach ($item in $files) {
                if (!(Test-Path -LiteralPath ".local/$item" -PathType Leaf)) {throw "Missing .local/$item. See runtime/README.md"}
            }
            foreach($volume in 'rcd-wsl-721-zluda-ddfd719e-1223','rcd-python312-v1','rcd-blas-721','rcd-dnn-721'){
                $source=docker volume inspect --format '{{.Mountpoint}}' $volume
                if ($LASTEXITCODE -or $source -ne "/var/lib/docker/volumes/$volume/_data"){throw "Missing local dependency $volume"}
            }
            if ($Check) {
                Write-Output 'Docker Desktop, GPU device, local files and dependency volumes detected. No changes made.'
                return
            }
            $mode=if($BinaryOnly){'binary'}else{'all'}
            wsl -d docker-desktop -e sh "$repo/installer/deploy-runtime.sh" "$repo" $mode
            if ($LASTEXITCODE){throw 'Staging failed'}
        }
        $config.runtimes['radeon-cuda']=@{path=$exe}
    }
    # Update the running engine first. The hash lets reload-docker.sh refuse
    # the change if another program edits the configuration in the meantime.
    $raw=wsl -d docker-desktop -e sh "$repo/installer/reload-docker.sh" read
    if ($LASTEXITCODE){throw 'Cannot read running Docker configuration'}
    $bytes=[Convert]::FromBase64String(($raw -join ''))
    $hash=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
    $active=[Text.Encoding]::UTF8.GetString($bytes)|ConvertFrom-Json -AsHashtable
    if (!$active.Contains('runtimes')) {$active['runtimes']=@{}}
    $current=$active.runtimes['radeon-cuda']
    if ($current -and $current.path -ne $exe){throw 'Different live runtime already registered'}
    if ($Unregister) {$active.runtimes.Remove('radeon-cuda')}
    else {$active.runtimes['radeon-cuda']=@{path=$exe}}
    $data=[Text.Encoding]::UTF8.GetBytes(($active|ConvertTo-Json -Depth 100))
    [Convert]::ToBase64String($data) | wsl -d docker-desktop -e sh "$repo/installer/reload-docker.sh" apply $hash
    if ($LASTEXITCODE){throw 'Docker Desktop live configuration failed'}
    Start-Sleep -Seconds 2
    $names=docker info --format '{{range $key, $value := .Runtimes}}{{$key}} {{end}}'
    if ($LASTEXITCODE -or (($names.Split(' ') -contains 'radeon-cuda') -eq [bool]$Unregister)) {throw 'Runtime registration verification failed'}
    # Save the user's configuration only after the engine accepted the change.
    if (Test-Path $file) {Copy-Item $file "$file.rcd-$(Get-Date -Format yyyyMMddHHmmss).bak"}
    $config|ConvertTo-Json -Depth 100|Set-Content -Encoding utf8NoBOM "$file.rcd-next"
    Move-Item -Force "$file.rcd-next" $file
    Write-Output "Docker runtimes: $names"
} finally {Pop-Location}
