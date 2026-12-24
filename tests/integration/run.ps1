# SPDX-License-Identifier: MPL-2.0
param(
    [string]$AppBinary, [switch]$Math, [switch]$AutoLift, [switch]$NobleLoader, [string]$LiftCubin,
    [ValidateSet('hetgpu','nbas','rust')][string]$Lifter = 'nbas',
    [Parameter(Mandatory,Position=0)][string]$Image,
    [Parameter(Position=1,ValueFromRemainingArguments)][string[]]$Command,
    [string]$Volume = 'rcd-wsl-721-zluda-ddfd719e-1223'
)
$ErrorActionPreference = 'Stop'
if ($Volume -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_.-]+$') { throw 'Expected a Docker volume name' }
docker volume inspect $Volume | Out-Null
if ($LASTEXITCODE) { throw "Missing runtime volume $Volume" }
$info = (docker image inspect $Image | ConvertFrom-Json)[0]
if (!$info -or $info.Os -ne 'linux') { throw 'Pull the Linux image first' }
$old = $info.Config.Env | Where-Object { $_ -like 'LD_LIBRARY_PATH=*' } | Select-Object -First 1
$libs = '/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/usr/local/cuda/lib64'
if ($old) { $libs += ':' + ($old -replace '^LD_LIBRARY_PATH=', '') }
$extra = @()
if ($Math) {
    foreach ($v in 'rcd-math-721','rcd-blas-721') {
        docker volume inspect $v | Out-Null
        if ($LASTEXITCODE) {throw "Missing $v"}
    }
    $proxy=(Resolve-Path "$PSScriptRoot/../../.local/blas-hook").Path
    $extra+=@('-v','rcd-math-721:/math:ro','-v','rcd-blas-721:/blas:ro','-v',"${proxy}:/blas-hook:ro")
    $libs="/blas-hook:/math/opt/rocm-7.2.1/lib:/blas/opt/rocm-7.2.1/lib:$libs"
}
if ($NobleLoader) {
    $entry = @($info.Config.Entrypoint | Where-Object { $_ })
    if (!$entry.Count -or !$entry[0].StartsWith('/')) { throw 'Requires an absolute ELF entrypoint' }
    if (!$Command) { $Command = @($info.Config.Cmd | Where-Object { $_ }) }
    $extra += @('--entrypoint','/rcd/noble/ld-linux-x86-64.so.2')
    $Command = @('--library-path',"/rcd/noble:$libs") + $entry + $Command
}
if ($AutoLift -and !$PSBoundParameters.ContainsKey('Lifter')) { $Lifter='rust' }
if ($Lifter -in @('rust','auto') -and !$AutoLift) { throw 'Rust requires -AutoLift' }
if ($AutoLift) {
    if ($Lifter -ne 'rust') { throw 'AutoLift requires Rust. Use -LiftCubin for offline backends.' }
    if ($LiftCubin -or $NobleLoader) { throw 'AutoLift requires the native Linux loader and original input' }
    $hook = (Resolve-Path "$PSScriptRoot/../../.local/hook").Path
    $key = $info.Id.Replace('sha256:','')
    $extra += @('--shm-size=512m','-v',"${hook}:/hook:ro",'-v',"rcd-cache-${key}:/rcdcache")
    $oldPreload = $info.Config.Env | Where-Object { $_ -like 'LD_PRELOAD=*' } | Select-Object -First 1
    $preload = '/hook/register.so'
    if ($oldPreload) { $preload += ':' + ($oldPreload -replace '^LD_PRELOAD=', '') }
    $extra += @('-e',"LD_PRELOAD=$preload")
    $libs = "/hook:$libs"
}
if ($AppBinary) {
    if ($LiftCubin -or $NobleLoader -or !(Test-Path -LiteralPath $AppBinary -PathType Leaf)) { throw 'Expected a local Linux executable' }
    $exe = (Resolve-Path -LiteralPath $AppBinary).Path
    $extra += @('--mount',"type=bind,src=$exe,dst=/rcd-app,readonly",'--entrypoint','/rcd-app')
}
function Invoke-RcdContainer {
docker run @extra --rm --network=none --device=/dev/dxg -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v "${Volume}:/rcd:ro" -e HSA_ENABLE_DXG_DETECTION=1 -e "LD_LIBRARY_PATH=$libs" $info.Id @Command
exit $LASTEXITCODE
}
if ($LiftCubin) {
    if ($Math -or $NobleLoader -or $Command) { throw 'LiftCubin runs the fixed store_tid test probe only' }
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("rcd-" + [guid]::NewGuid() + ".ptx")
    $savedPath = $env:PATH
    try {
        $env:PATH = "$PSScriptRoot/../../.local/bin;$env:PATH"
        python "$PSScriptRoot/../../lift/tools/rcd.py" recover $LiftCubin $tmp --lifter $Lifter
        if ($LASTEXITCODE) { throw 'PTX recovery failed' }
        $extra = @('--mount',"type=bind,src=$tmp,dst=/recovered.ptx,readonly")
        $Command = @('/rcd/probe','/recovered.ptx')
        Invoke-RcdContainer
    } finally {
        $env:PATH = $savedPath
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp }
    }
} else { Invoke-RcdContainer }
