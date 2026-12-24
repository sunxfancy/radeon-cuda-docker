# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    python -m pip install --no-deps --only-binary=:all: --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.11 --implementation cp --abi cp311 --target .local/llm/packages transformers==4.48.3 tokenizers==0.21.0 safetensors==0.5.2 huggingface_hub==0.28.1 regex==2024.11.6
    if ($LASTEXITCODE) { throw 'Python wheels unavailable' }
    python tools/setup_qwen.py
    if ($LASTEXITCODE) { throw 'Qwen download failed' }
} finally { Pop-Location }
