# SPDX-License-Identifier: MPL-2.0

<#
.SYNOPSIS
Build the runtime, lifter and hook from PowerShell.

.DESCRIPTION
Passes the options to tools/build.sh, which does the work. On Windows it
runs inside a WSL2 distribution. On Linux it runs directly. See
docs/packages.md for the packages to install first.

Build output goes to build/rcd and packages go to dist. Without options
this makes a debug build for the CPU of the Linux system.

.PARAMETER Arch
Target CPU: x86_64, aarch64 (or arm64), or all. Default: the current CPU.

.PARAMETER Release
Build with optimizations.

.PARAMETER Test
Run the Python, Rust and hook tests. Hook tests are skipped when building
for a different CPU.

.PARAMETER Package
Create the archives in dist. Implies -Release.

.PARAMETER Offline
Use only dependencies that are already cached.

.PARAMETER BundleDeps
Create the explicitly named offline variant of the self-contained x86_64 package. Implies
-Package. Requires -Arch x86_64 on other CPUs and cannot be used with all.

.PARAMETER Clean
Delete build/rcd first. On its own it only cleans. The download cache in
build/pack-cache is kept.

.PARAMETER Distro
WSL2 distribution used on Windows. Default: Ubuntu.

.EXAMPLE
./tools/build.ps1 -Test

.EXAMPLE
./tools/build.ps1 -Arch all -Package -Test

.EXAMPLE
./tools/build.ps1 -Clean
#>
param(
    [ValidateSet('all','x86_64','aarch64','arm64')][string]$Arch,
    [switch]$Release, [switch]$Test, [switch]$Package, [switch]$Offline,
    [switch]$BundleDeps, [switch]$Clean, [string]$Distro='Ubuntu'
)
$ErrorActionPreference='Stop'
$options=@('tools/build.sh')
if ($Arch) { $options+=@('--arch',$Arch) }
# Convert each switch to the matching build.sh option.
foreach ($key in 'Release','Test','Package','Offline','BundleDeps','Clean') {
    if ($PSBoundParameters[$key]) { $options+='--'+$key.ToLower().Replace('bundledeps','bundle-deps') }
}
Push-Location "$PSScriptRoot/.."
try {
    if ($IsLinux) { bash @options } else { wsl.exe -d $Distro -e bash @options }
    if ($LASTEXITCODE) { throw "Build failed ($LASTEXITCODE)" }
} finally { Pop-Location }
