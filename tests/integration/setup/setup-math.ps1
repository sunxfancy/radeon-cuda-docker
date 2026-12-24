# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    $root=(Resolve-Path .local).Path
    $packages=@(
        'h/hipfft/hipfft_1.0.22.70201-81~24.04_amd64.deb 6db6e59316bfcf2489a739e34ac35739fdcb2c6588bf3c16debcdaae0ebdfe60'
        'h/hipsparse/hipsparse_4.2.0.70201-81~24.04_amd64.deb 937a90935e3ec58d22f65ea6b64df190d51f46cca7a0042e0a74b3419a440658'
        'r/rocfft/rocfft_1.0.36.70201-81~24.04_amd64.deb 04a122d1b89ff36e1ca3714c7668cfd5c9e96e29371434d9c55e6717b5c3ae32'
        'r/rocsparse/rocsparse_4.2.0.70201-81~24.04_amd64.deb fecb1a57e08e79bc988dbfc02199b40d6eb57eedafea52844d7389c6f8aedb7a'
    )
    $packages | ForEach-Object {
        $part,$hash=$_ -split ' '
        $path="$root/"+($part.Split('/')[-1])
        if (!(Test-Path $path)) {curl.exe -fsSL --retry 3 "https://repo.radeon.com/rocm/apt/7.2.1/pool/main/$part" -o "$path.part"
            if($LASTEXITCODE -or (Get-FileHash "$path.part").Hash -ne $hash){throw "Download failed: $part"}
            Move-Item -LiteralPath "$path.part" -Destination $path}
        if((Get-FileHash $path).Hash -ne $hash){throw "Digest mismatch: $part"}
    }
    $files=foreach ($pkg in $packages) { '/pkgs/'+($pkg.Split(' ')[0].Split('/')[-1]) }
    $src=(Resolve-Path .local).Path
    docker run --rm --network none -v "${src}:/pkgs:ro" -v rcd-math-721:/math nvidia/cuda:12.8.1-base-ubuntu24.04 bash -ec 'for pkg do dpkg-deb -x "$pkg" /math; done' bash @files
    if($LASTEXITCODE){throw 'math setup failed'}
    docker run --rm --network none -v rcd-math-721:/math nvidia/cuda:12.8.1-base-ubuntu24.04 bash -ec 'cd /math/opt/rocm-7.2.1/lib;ln -sfn libhipfft.so.0 libhipfft.so;ln -sfn librocsparse.so.1 librocsparse.so'
    if($LASTEXITCODE){throw 'math symlinks failed'}
} finally {Pop-Location}
