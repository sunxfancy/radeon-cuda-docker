# SPDX-License-Identifier: MPL-2.0
param([switch]$ResNet18,[switch]$Prefix,[switch]$Mnist,[switch]$SingleEngine)
$ErrorActionPreference='Stop'
if ($SingleEngine -and (!$ResNet18 -or $Prefix)) { throw 'Use -SingleEngine with -ResNet18' }
if ($Mnist) {
    if ($ResNet18 -or $Prefix) {throw 'Choose one network'}
    & "$PSScriptRoot/../setup/setup-assets.ps1" -Set mnist
}
& "$PSScriptRoot/../setup/build-hook.ps1" -Target deferred -Stage
Push-Location "$PSScriptRoot/../../.."
$name="rcd-trt-$([guid]::NewGuid().ToString('N'))"
try {
    $mount=@()
    if ($Mnist) {$mount=@('-v',"${PWD}/.local/mnist:/mnist:ro")}
    docker run @mount --rm -d --name $name --tmpfs /trt:exec,size=10g --tmpfs /tmp:exec,size=10g --device=/dev/dxg -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-ddfd719e-1223:/rcd:ro -v rcd-blas-721:/blas:ro -v rcd-dnn-721:/dnn:ro -v "${PWD}/.local/hook:/hook:ro" -v "${PWD}/tests/integration/tensorrt:/cases:ro" -v "${PWD}/tests/tools/rcd_measure.py:/support/rcd_measure.py:ro" -v "${PWD}/tools/packages/fetch_trt108.py:/fetch_trt108.py:ro" -v rcd-net:/net:ro -v rcd-ort-121-verified:/ort:ro --tmpfs /rcdcache -e HSA_ENABLE_DXG_DETECTION=1 pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime sleep 14400
    if($LASTEXITCODE){throw 'Failed to start build test'}
    try {
        if ($Mnist -or $ResNet18 -or $Prefix) {
            docker exec $name python -u /fetch_trt108.py
        } else {
            docker exec $name python -m pip install --no-compile --no-cache-dir --no-deps --target /trt tensorrt-cu12-bindings==10.8.0.43 tensorrt-cu12-libs==10.8.0.43
        }
        if($LASTEXITCODE){throw 'TensorRT installation failed'}
        docker network disconnect bridge $name
        if($LASTEXITCODE){throw 'Network isolation failed'}
        # The container runs the native worker. Legacy oracle tests run in Linux CI.
        docker exec $name test -x /hook/bin/rcd-het
        if ($LASTEXITCODE){throw 'Missing native CUDA worker'}
        $case='/cases/trt_build.py'
        $extra=@()
        $profile=@()
        if ($Mnist) {
            docker exec $name python /cases/bench_train.py
            if ($LASTEXITCODE){throw 'MNIST training failed'}
            $case='/cases/bench_trt.py'
            $profile=@('-e','RCD_TRT_ESTIMATE_L2=1')
        }
        if ($ResNet18 -or $Prefix) {
            $extra=@('--resnet18')
            if ($Prefix){$extra+='--prefix'}
            if ($SingleEngine){$extra+='--single'}
            docker exec -e PYTHONPATH=/ort $name python /cases/trt_reference.py @extra
            if ($LASTEXITCODE){ throw 'CPU reference failed' }
            $profile=@('-e','RCD_TRT_ESTIMATE_L2=1','-e','RCD_TRT_STAGE2=1')
        }
        $libs='/trt/tensorrt_libs:/hook/trt-experimental:/hook:/rcd/zluda:/blas/opt/rocm-7.2.1/lib:/dnn/opt/rocm-7.2.1/lib:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:/opt/conda/lib'
        docker exec @profile -e RCD_LAZY_GLOBAL_V2=1 -e ZLUDA_CC=8.0 -e PYTHONPATH=/trt:/support -e RCD_PER_KERNEL=1 -e "LD_LIBRARY_PATH=$libs" $name timeout 1200 /rcd/noble/ld-linux-x86-64.so.2 --library-path "/rcd/noble:$libs" --preload /hook/register.so:libcudart.so.12 /opt/conda/bin/python -u $case @extra
        if($LASTEXITCODE){throw 'TensorRT engine failed'}
    } finally {docker stop $name | Out-Null}
} finally {Pop-Location}
