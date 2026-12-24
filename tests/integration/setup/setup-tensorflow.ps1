# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
docker run --rm -v rcd-tf-2181-local:/tf pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime python -m pip install --no-cache-dir --no-compile --upgrade --target /tf tensorflow==2.18.1
if ($LASTEXITCODE) {throw 'TensorFlow installation failed'}
& "$PSScriptRoot/build-hook.ps1" -Target dnn9 -Stage
