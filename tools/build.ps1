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
Target CPU: x86_64. Default: the current CPU.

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
Create the explicitly named offline variant of the self-contained package. Implies
-Package.

.PARAMETER Cdna
Build the pinned ZLUDA driver for CDNA 3 and 4 with Linux Cargo.

.PARAMETER CdnaMfma
Enable CDNA with experimental native matrix instructions.

.PARAMETER Clean
Delete build/rcd first. On its own it only cleans. The download cache in
build/pack-cache is kept.

.PARAMETER Distro
WSL2 distribution used on Windows. Default: Ubuntu.

.EXAMPLE
./tools/build.ps1 -Test

.EXAMPLE
./tools/build.ps1 -Arch x86_64 -Package -Test

.EXAMPLE
./tools/build.ps1 -Clean
#>
param(
    [ValidateSet('all','x86_64')][string]$Arch,
    [switch]$Release, [switch]$Test, [switch]$Package, [switch]$Offline,
    [switch]$Cdna, [switch]$CdnaMfma, [switch]$BundleDeps, [switch]$Clean, [string]$Distro='Ubuntu'
)
$ErrorActionPreference='Stop'
$options=@('tools/build.sh')
if ($Cdna) { $options+='--cdna' }
if ($CdnaMfma) { $options+='--cdna-mfma' }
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
