# SPDX-License-Identifier: MPL-2.0
param([ValidateSet('sd','sdxl')][string]$Model='sd',[string]$Snapshot)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    if (!$Snapshot) {
        if ($Model -eq 'sdxl') {
            $Snapshot="$HOME/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b"
        } else {
            $src=Get-ChildItem "$HOME/.cache/huggingface/hub/models--stable-diffusion-v1-5--stable-diffusion-v1-5/snapshots" -Directory |
                Where-Object {Test-Path "$($_.FullName)/tokenizer/vocab.json"} | Select-Object -First 1
            $Snapshot=$src.FullName
        }
    }
    if (!$Snapshot -or !(Test-Path "$Snapshot/model_index.json") -or !(Test-Path "$Snapshot/tokenizer/vocab.json")) {
        throw "Supply -Snapshot with the $Model Diffusers configuration and tokenizers"
    }
    if ($Model -eq 'sdxl') {
        $checkpoint='.local/xl/sd_xl_base_1.0.safetensors'
        if (!(Test-Path $checkpoint)) {throw "Place the official SDXL base checkpoint in $checkpoint"}
        if ((Get-FileHash $checkpoint -Algorithm SHA256).Hash -ne '31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b') {throw 'SDXL base checkpoint hash mismatch'}
    }
    $dest=if ($Model -eq 'sdxl') {'.local/xlconfig'} else {'.local/sdconfig'}
    python -c "import shutil,sys;shutil.copytree(sys.argv[1],sys.argv[2],ignore=shutil.ignore_patterns('*.bin','*.safetensors','*.onnx'),dirs_exist_ok=True)" $Snapshot $dest
    if($LASTEXITCODE){throw 'SD configuration copy failed'}
    python -m pip install --target .local/sdpkg --no-deps diffusers==0.32.2 accelerate==1.3.0 importlib_metadata==10.2.0 zipp==4.1.2
    if($LASTEXITCODE){throw 'SD dependencies failed'}
} finally { Pop-Location }
