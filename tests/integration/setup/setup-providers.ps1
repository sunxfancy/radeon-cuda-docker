# SPDX-License-Identifier: MPL-2.0
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    $image='pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime'
    docker run --rm -v rcd-ort-121-verified:/ort $image python -m pip install --upgrade --no-cache-dir --no-compile --no-deps --target /ort onnxruntime-gpu==1.21.0 onnx==1.17.0 protobuf==5.29.4 flatbuffers==25.2.10
    if($LASTEXITCODE){throw 'ONNX packages'}
    docker run --rm -v rcd-trt-108:/trt $image python -m pip install --upgrade --no-cache-dir --no-compile --no-deps --target /trt tensorrt-lean-cu12-bindings==10.8.0.43 tensorrt-lean-cu12-libs==10.8.0.43
    if($LASTEXITCODE){throw 'TensorRT Lean packages'}
    & "$PSScriptRoot/setup-assets.ps1" -Set vision
    docker run --rm --network none -v rcd-ort-121-verified:/ort:ro -e PYTHONPATH=/ort -v rcd-net:/net -v "${PWD}/.local/vision:/vision:ro" -v "${PWD}/tests/integration/onnxruntime/export_ort.py:/export.py:ro" pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime python /export.py
    if($LASTEXITCODE){throw 'ONNX export'}
} finally {Pop-Location}
