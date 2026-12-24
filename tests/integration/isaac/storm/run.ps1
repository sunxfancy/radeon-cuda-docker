# SPDX-License-Identifier: MPL-2.0
# Run explicitly on Windows Docker Desktop with the radeon-cuda runtime.
param([string]$WorkDir = (Join-Path $PSScriptRoot '../../../../.local/isaac-storm'))
$ErrorActionPreference = 'Stop'
if ($env:ACCEPT_EULA -ne 'Y') { throw 'Set ACCEPT_EULA=Y after accepting the NVIDIA Isaac Sim EULA.' }

$inputs = (New-Item -Type Directory -Force (Join-Path $WorkDir inputs)).FullName
$output = (New-Item -Type Directory -Force (Join-Path $WorkDir output)).FullName
function Get-InputFile($Name, $Url, $Hash) {
    $path = Join-Path $inputs $Name
    if ((Test-Path -LiteralPath $path) -and (Get-FileHash $path).Hash -eq $Hash) { return }
    curl.exe --fail --location --silent --show-error --retry 2 $Url -o "$path.partial"
    if ($LASTEXITCODE -or (Get-FileHash "$path.partial").Hash -ne $Hash) { throw "Download failed verification: $Name" }
    Move-Item -Force -LiteralPath "$path.partial" -Destination $path
}

Get-InputFile openusd.tgz 'https://codeload.github.com/PixarAnimationStudios/OpenUSD/tar.gz/refs/tags/v25.11' 'C37C633B5037A4552F61574670ECCA8836229B78326BD62622F3422671188667'
Get-InputFile vkheaders.tgz 'https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/refs/tags/vulkan-sdk-1.4.321.0' '17F8FF30FD79FB7531EFCB7C78C02C17A595208D482A150F06836B0CA97EF8F2'
Get-InputFile vk_enum_string_helper.h 'https://raw.githubusercontent.com/KhronosGroup/Vulkan-Utility-Libraries/vulkan-sdk-1.4.321.0/include/vulkan/vk_enum_string_helper.h' '1CB84C8DA1B8E1F4BC294CB22F1FB03731C0A9AE9922B240F917412C23653C02'
Get-InputFile vk_mem_alloc.h 'https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/v3.2.1/include/vk_mem_alloc.h' '1869D860B9713DDA74F9D226D85B3A16C1C360B5430E56B5A54131C4D9FDF168'
Get-InputFile mesa.deb 'https://ppa.launchpadcontent.net/kisak/kisak-mesa/ubuntu/pool/main/m/mesa/mesa-vulkan-drivers_26.3.3~kisak1~n_amd64.deb' '0183df09648181a6298906210d65b4e35079d0531d6d9bc5ff377f84deab9f8c'

$driverFiles = wsl -d docker-desktop --exec find /usr/lib/wsl/drivers -name amdxc64.so
if ($LASTEXITCODE -or !$driverFiles) { throw 'AMD WSL D3D12 driver not found' }
$driverDirs = $driverFiles | ForEach-Object {
    if ($_ -match '^(/usr/lib/wsl/drivers/[^/]+)/') { $Matches[1] }
} | Sort-Object -Unique
if (!$driverDirs) { throw 'Cannot identify the AMD driver directories' }
$mounts = foreach ($path in $driverDirs) { '--mount'; "type=bind,source=$path,target=$path,readonly" }
docker --context desktop-linux run --rm --runtime=radeon-cuda --user root -e ACCEPT_EULA @mounts `
    --mount "type=bind,source=$inputs,target=/inputs,readonly" `
    --mount "type=bind,source=$PSScriptRoot,target=/manual,readonly" `
    --mount "type=bind,source=$output,target=/out" --entrypoint bash `
    nvcr.io/nvidia/isaac-sim:6.0.1 /manual/run.sh
if ($LASTEXITCODE) { throw "Storm camera test failed ($LASTEXITCODE)" }
Write-Output (Join-Path $output storm-vulkan.png)
