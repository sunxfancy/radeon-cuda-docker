# SPDX-License-Identifier: MPL-2.0
param([ValidateSet('rust')][string]$Lifter='rust',[string]$ValidationHook,[string]$UserScript,[string[]]$ScriptArgs=@(),[switch]$NoMiReuse,[switch]$LayerProfile,[switch]$QuietDnn,[switch]$CompareGraph,[switch]$MeasureInference,[switch]$TFRoot,[switch]$TensorFlowTrain,[ValidateSet('MobileNetV2','ResNet50','EfficientNetB0')][string]$ImageNet,[switch]$TensorFlowOps,[switch]$TensorFlowModels,[switch]$AsyncLaunch,[string]$Bench="fp16-flash",[switch]$TorchSDPA,[switch]$NativeSDPA,[switch]$AOTriton,[ValidateSet(256,512)][int]$SdSize=256,[switch]$Graph,[switch]$Dnn,[switch]$SpeechTest,[switch]$NoCudnn,[switch]$WaitForImage, [switch]$Hook, [switch]$Blas, [switch]$TraceBlas, [switch]$VisionOps, [string]$Question, [ValidateRange(1,128)][int]$NewTokens=16, [string]$Op="both")
$ErrorActionPreference = 'Stop'
$modelRoot=if ($env:RCD_MODEL_ROOT) {$env:RCD_MODEL_ROOT} else {"$HOME/.ssui-dev/models"}
if ($UserScript) {
    if ($Op -ne 'both' -or $AOTriton -or $TFRoot) {throw 'Use -UserScript on its own'}
    $scriptPath=(Get-Item -LiteralPath $UserScript -ErrorAction Stop)
    if ($scriptPath.PSIsContainer -or $scriptPath.Extension -ne '.py') {throw 'Expected a Python file'}
    $Hook=$Blas=$Graph=$TorchSDPA=$true
    $Op='user'
}
if ($TorchSDPA) {
    $NativeSDPA=$true
    if ($Op -eq 'qbench' -and !$PSBoundParameters.ContainsKey('Bench')) {$Bench='fp16-default'}
    if (!$Hook -or $TFRoot -or $Op -in 'tensorflow','ort','ortnet','trt') {throw 'TorchSDPA needs the pinned torch image and -Hook'}
}
$image = 'pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime'
$expected = 'sha256:40472de84a38292fd1a8f38fbd75ca2e96804c314a18601ec1ccd06bacb525fc'
$deadline = (Get-Date).AddHours(6)
Write-Output "Waiting for $image at $(Get-Date -Format o)"
do {
    $id = docker image inspect --format '{{.Id}}' $image 2>$null
    if ($id) { break }
    if (!$WaitForImage -or (Get-Date) -gt $deadline) { throw 'Image not available' }
    Start-Sleep -Seconds 30
} while ($true)
# Docker containerd reports the manifest hash. Its config.digest is $expected.
$manifest = 'sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee'
if ($id -notin @($expected,$manifest)) { throw "Unexpected image ID $id" }
$libs = '/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:/usr/local/cuda/lib64:/opt/conda/lib'
$workloads=$PSScriptRoot
$cudaTests=(Resolve-Path "$PSScriptRoot/cuda").Path
$opts = @('run','--rm','--network=none','--device=/dev/dxg','-v','/usr/lib/wsl/lib:/usr/lib/wsl/lib:ro',
    '-v','rcd-wsl-721-zluda-ddfd719e-1223:/rcd:ro','-v',"${workloads}/pytorch/torch_probe.py:/torch_probe.py:ro",
    '-e','HSA_ENABLE_DXG_DETECTION=1','-e',"LD_LIBRARY_PATH=$libs")
if ($Hook) {
    $opts+=@("--shm-size=512m","-e","RCD_CONTEXT_OWNS_MODULES=1","-e","RCD_PER_KERNEL=1")
    $libs="/hook:$libs"
    if ($ValidationHook) {
        if ($Lifter -ne 'rust') {throw 'ValidationHook requires -Lifter rust'}
        $dir=(Resolve-Path -LiteralPath $ValidationHook).Path
        # Only driver shims and native tools are visible.
        # Every validation run starts with its own empty, disposable cache.
        $files=@('version',
                'register.so','libcuda.so','libcuda.so.1','bin/rcd-het','bin/ptxas',
                'bin/cuobjdump','bin/nvdisasm')
        if ($Op -eq 'tensorflow') {
            $files+='dnn9.so'
            if ($Graph) { $files+='graph.so' }
        }
        foreach ($file in $files) {
            $source=(Resolve-Path -LiteralPath "$dir/$file").Path
            $opts+=@('--mount',"type=bind,src=$source,dst=/hook/$file,readonly")
        }
        $opts+=@('--tmpfs','/rcdcache:size=1g')
    } else {
        $dir=(Resolve-Path "$PSScriptRoot/../../.local/hook").Path
        $opts+=@('-v',"${dir}:/hook:ro",'-v','rcd-torch-cu124-cache:/rcdcache')
    }
}
if ($NoMiReuse) { $opts+=@('-e','RCD_NO_MI_REUSE=1') }
if ($LayerProfile) { $opts+=@('-e','RCD_LAYER_PROFILE=1') }
if ($CompareGraph) {
    if (!$MeasureInference -or !$ImageNet) {throw 'CompareGraph requires ImageNet measurement'}
    $opts+=@('-e','RCD_COMPARE_GRAPH=1')
}
if ($MeasureInference) {
    $opts+=@('-e','RCD_MEASURE=1','-v',"${workloads}/../tools/rcd_measure.py:/rcd_measure.py:ro")
}
if ($Op -eq 'model') {
    if (!($Hook -and $Blas)) { throw 'Model requires -Hook -Blas' }
    & "$PSScriptRoot/setup/setup-assets.ps1" -Set mnist
    $data=(Resolve-Path "$PSScriptRoot/../../.local/mnist").Path
    $opts+=@('-v',"${data}:/mnist:ro",'-v',"${workloads}/pytorch/torch_model.py:/torch_model.py:ro")
}
if ($Op -in @('resnet18','mobilenet_v2','squeezenet1_1')) {
    if ($VisionOps) {
        $opts+=@('-e','RCD_VISION=1','-v',"${workloads}/pytorch/vision_ops.py:/vision_ops.py:ro",'-v',"${cudaTests}/vision.cu:/vision.cu:ro")
    }
    $weights=(Resolve-Path "$PSScriptRoot/../../.local/vision").Path
    $opts+=@('-v',"${weights}:/weights:ro",'-v',"${workloads}/pytorch/torch_vision.py:/torch_vision.py:ro")
}
if ($Op -in @('qwen','qwen-native','qwen-generate','qwen-smoke','qbench','gqa')) {
    if (!$Blas) { throw 'Qwen requires -Blas' }
    $opts+=@('-e',"RCD_NEW=$NewTokens")
    if ($Op -eq 'qwen-generate') { $opts+=@('-e','RCD_GENERATE=1') }
    $benchFile=if ($Bench -eq 'sdpa-check') {'sdpa_check.py'} else {'qbench.py'}
    $opts+=@("-v","${workloads}/pytorch/${benchFile}:/qbench.py:ro","-e","BENCH=$Bench")
    if ($Bench -match '-default$' -and !$TorchSDPA) {throw "Use -TorchSDPA"}
    if ($Bench -match '-cudnn$|^sdpa-check$' -and !$NativeSDPA) {throw "Use -NativeSDPA"}
    if ($Op -eq "qbench") {
        $opts+=@("-e","RCD_AOT_QUIET=1","-e","OMP_NUM_THREADS=4")
        if ($env:RCD_QBENCH_PACKAGES) {$opts+=@("-v","$($env:RCD_QBENCH_PACKAGES):/llm/packages:ro")}
    }
    if ($Bench -eq "profile") {$opts+=@("-v","${workloads}/pytorch/decode_profile.py:/decode_profile.py:ro")}
    $llmdir=(Resolve-Path "$PSScriptRoot/../../.local/llm").Path
    $opts+=@('-v',"${llmdir}:/llm:ro",'-e','PYTHONPATH=/llm/packages','-e','HF_HUB_OFFLINE=1',
        '-e','PYTHONUTF8=1','-v',"${workloads}/pytorch/torch_qwen.py:/torch_qwen.py:ro")
    if ($Op -ne 'qwen-native') { $opts+=@(
        '-v',"${workloads}/pytorch/vision_ops.py:/vision_ops.py:ro",'-v',"${cudaTests}/qwen.cu:/qwen.cu:ro") }
    if ($Op -eq 'qwen-smoke') { $opts+=@('-e','RCD_SYNTHETIC=1') }
    if ($Question) { $opts+=@('-e',"RCD_QUESTION=$Question") }
    if ($Op -eq 'qwen-native') { $opts+=@('-e','RCD_NATIVE=1','-e','OMP_NUM_THREADS=4') }
}
if ($Op -in 'bge','clip','cosy','whisper') {
    $weights=switch ($Op) {
        'bge' {if ($env:RCD_BGE_SNAPSHOT) {$env:RCD_BGE_SNAPSHOT} else {(Get-ChildItem "$HOME/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots" -Directory | Where-Object {Test-Path "$($_.FullName)/model.safetensors"}|Select-Object -First 1).FullName}}
        'clip' {"$modelRoot/video-smoke/sd1"}
        'cosy' {"$modelRoot/CosyVoice2-0.5B/CosyVoice-BlankEN"}
        'whisper' {"$modelRoot/whisper"}
    }
    $weights=(Resolve-Path $weights).Path
    $packages=(Resolve-Path "$PSScriptRoot/../../.local/llm/packages").Path
    $opts+=@('-v',"${weights}:/weights:ro",'-v',"${packages}:/packages:ro",'-v',"${workloads}/pytorch/torch_ssui.py:/torch_ssui.py:ro",
        '-e','PYTHONPATH=/packages','-e','HF_HUB_OFFLINE=1','-e','OMP_NUM_THREADS=4')
}
if ($Op -in 'train','attention','transformer','sdpa16','sdpabf','flash','flashbf','amp16','ampbf') {
    $opts+=@('-v',"${workloads}/pytorch/torch_learning.py:/torch_extra.py:ro",'-e','OMP_NUM_THREADS=4')
}
if ($Op -in 'grad','dag') {
    if (!$Graph){throw 'Use -Graph'}
    $opts+=@('-v',"${workloads}/pytorch/torch_${Op}.py:/torch_extra.py:ro")
}
if ($Op -in 'sd','sdxl') {
    $opts+=@('-e',"RCD_SD_SIZE=$SdSize")
    $root=(Resolve-Path "$PSScriptRoot/../../.local").Path
    if ($Op -eq "sdxl") {
        $weights="$root/xl"
        $config="$root/xlconfig"
    } else {
        $weights=(Resolve-Path "$modelRoot/video-smoke/sd1").Path
        $config="$root/sdconfig"
    }
    New-Item -ItemType Directory -Force "$root/sdout"|Out-Null
    $opts+=@('-v',"${weights}:/weights:ro",'-v',"${config}:/sdconfig:ro",'-v',"${root}/sdpkg:/sdpkg:ro",
        '-v',"${root}/llm/packages:/packages:ro",'-v',"${root}/sdout:/out",'-v',"${workloads}/pytorch/torch_${Op}.py:/torch_sd.py:ro",
        '-e','PYTHONPATH=/packages:/sdpkg','-e','HF_HUB_OFFLINE=1','-e','OMP_NUM_THREADS=4')
}
if ($SpeechTest) {
    if ($Op -ne 'whisper') { throw 'Use -Op whisper' }
    foreach ($asset in 'speech.wav','multilingual.tiktoken') {
        $file=(Resolve-Path "$PSScriptRoot/../../.local/$asset").Path
        $opts+=@('-v',"${file}:/${asset}:ro")
    }
    $opts+=@('-e','RCD_SPEECH_TEST=1')
}
if ($NoCudnn) { $opts+=@('-e','RCD_NO_CUDNN=1') }

if ($NativeSDPA) {
    if (!$Graph -or $AOTriton) {throw "NativeSDPA requires -Graph without -AOTriton"}
    $aot=(Resolve-Path "$PSScriptRoot/../../.local/aotriton").Path
    if (!(Test-Path "$aot/lib/flash.so")) {throw "Run tests/integration/setup/setup-aotriton.ps1 first"}
    $libs="/aot/lib:$libs"
    $opts+=@("-v","${aot}:/aot:ro")
}
if ($AOTriton) {
    $libs="/aot/lib:$libs"
    $aot=(Resolve-Path "$PSScriptRoot/../../.local/aotriton").Path
    if (!(Test-Path "$aot/lib/flash.so")) {throw "Run tests/integration/setup/setup-aotriton.ps1 first"}
    $pathIndex=[array]::FindIndex([string[]]$opts,[Predicate[string]]{param($item) $item.StartsWith("PYTHONPATH=")})
    if ($pathIndex -lt 0) { $opts+=@("-e","PYTHONPATH=/aot-start") }
    else { $opts[$pathIndex]=$opts[$pathIndex].Replace("PYTHONPATH=","PYTHONPATH=/aot-start:") }
    $adapter=(Resolve-Path "$PSScriptRoot/../../hook/aot_flash.py").Path
    $opts+=@("-v","${aot}:/aot:ro","-v","${adapter}:/aot-start/sitecustomize.py:ro")
}
$python='/opt/conda/bin/python'
if ($TFRoot) {
    if ($Op -ne 'tensorflow') { throw 'TFRoot requires -Op tensorflow' }
    docker volume inspect rcd-tf180-official-df6d9691 | Out-Null
    if ($LASTEXITCODE) { throw 'Stage the official TensorFlow layers first' }
    $id='nvidia/cuda:12.8.1-base-ubuntu24.04'
    $opts=$opts -replace '/usr/lib/wsl/lib:/usr/lib/wsl/lib:ro','/usr/lib/wsl/lib:/wsl-lib:ro'
    $libs=$libs.Replace('/usr/lib/wsl/lib','/wsl-lib')
}
$probe='/torch_probe.py'
$arguments=@($Op)
if ($UserScript) {
    $llmdir=(Resolve-Path "$PSScriptRoot/../../.local/llm").Path
    $opts+=@('-v',"$($scriptPath.FullName):/app.py:ro",'-v',"${llmdir}:/llm:ro",
        '-e','PYTHONPATH=/llm/packages','-e','HF_HUB_OFFLINE=1','-e','OMP_NUM_THREADS=4')
    $probe='/app.py'
    $arguments=$ScriptArgs
}
if ($Op -in 'tensorflow','ort','ortnet','trt') {
    if (!$Blas -or !$Hook -or !($Graph -or $Dnn)) {throw 'Provider tests require -Blas -Hook -Graph'}
    $proxy=(Resolve-Path "$PSScriptRoot/../../.local/blas-hook").Path
    $opts+=@('-v',"${proxy}:/blas-hook:ro")
}
if ($Op -eq 'tensorflow') {
    if (@($ImageNet,$TensorFlowModels,$TensorFlowTrain,$TensorFlowOps | Where-Object {$_}).Count -gt 1) {
        throw 'Choose one TensorFlow test'
    }
    $probe='/tensorflow_probe.py'
    if ($ImageNet) {
        $probe='/tensorflow_imagenet.py'
        $photo=(Resolve-Path "$PSScriptRoot/../../.local/vision/dog.jpg").Path
        $opts+=@('-v',"${photo}:/dog.jpg:ro",'-v','rcd-keras-models:/keras','-e','KERAS_HOME=/keras','-e',"RCD_IMAGENET=$ImageNet",'-e','TF_ENABLE_ONEDNN_OPTS=0')
    } elseif ($TensorFlowOps) {
        $probe='/tensorflow_ops.py'
    } elseif ($TensorFlowTrain -or $TensorFlowModels) {
        $probe=if ($TensorFlowTrain) {'/tensorflow_train.py'} else {'/tensorflow_models.py'}
        $data=(Resolve-Path "$PSScriptRoot/../../.local/mnist").Path
        $opts+=@('-v',"${data}:/mnist:ro",'-e','TF_ENABLE_ONEDNN_OPTS=0')
    }
    $opts+=@('-v',"${workloads}/tensorflow${probe}:${probe}:ro")

    $opts+=@('-v','rcd-math-721:/math:ro','-e','PYTHONFAULTHANDLER=1','-e','TF_FORCE_GPU_ALLOW_GROWTH=true','-e','TF_NUM_INTRAOP_THREADS=2','-e','TF_NUM_INTEROP_THREADS=2')
    if ($TFRoot) {
        $python='/usr/bin/python3.11'
        $opts+=@('--mount','type=volume,src=rcd-tf180-official-df6d9691,dst=/usr,volume-subpath=usr,readonly','-e','XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/local/cuda-12.3','-e','RCD_TF_ROOT=1')
        $libs="/math/opt/rocm-7.2.1/lib:/usr/local/cuda-12.3/lib64:$libs"
    } else {
        $libs="/math/opt/rocm-7.2.1/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cusolver/lib:$libs"
        $opts+=@('-v','rcd-tf-2181-local:/tf:ro','-e','PYTHONPATH=/tf','-v',"${PSScriptRoot}/../../.local/linux/nvidia/cuda_nvcc/nvvm/libdevice:/cuda-tools/nvvm/libdevice:ro",'-e','XLA_FLAGS=--xla_gpu_cuda_data_dir=/cuda-tools')
    }
}
if ($Op -in 'ort','ortnet','trt') {
    $libs="/math/opt/rocm-7.2.1/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cusolver/lib:$libs"
    $opts+=@('-v','rcd-math-721:/math:ro','-e','PYTHONFAULTHANDLER=1')

    $provider=if($Op -eq 'trt'){'tensorrt'}else{'onnxruntime'}
    $probe=if($Op -eq 'trt'){'/trt_probe.py'}else{'/ort_probe.py'}
    $opts+=@('-v',"${workloads}/${provider}${probe}:${probe}:ro",'-v','rcd-ort-121-verified:/ort:ro','-v','rcd-trt-108:/trt:ro','-e','PYTHONPATH=/ort:/trt','-w','/tmp')
    $libs="/trt/tensorrt_lean_libs:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:/opt/conda/lib/python3.11/site-packages/nvidia/curand/lib:$libs"
    if ($Op -eq 'ortnet') {
        $opts+=@('-v','rcd-net:/net:ro','-e','RCD_NET=1')
    }
}
$preload=@()
if ($Hook) { $preload+='/hook/register.so' }
if ($Blas) {
    docker volume inspect rcd-blas-721 | Out-Null
    if ($LASTEXITCODE) { throw 'Run tests/integration/setup/setup-blas.ps1 first' }
    $opts+=@('-v','rcd-blas-721:/blas:ro','-e','RCD_VERIFY_BLAS=1','-e','ROCBLAS_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/rocblas/library',
             '-e','HIPBLASLT_TENSILE_LIBPATH=/blas/opt/rocm-7.2.1/lib/hipblaslt/library')
    $libs="/blas/opt/rocm-7.2.1/lib:$libs"
    $preload+=@('/rcd/zluda/libcublasLt.so.12',$(if ($Op -in 'tensorflow','ort','ortnet','trt') {'/blas-hook/libcublas.so.12'} else {'/rcd/zluda/libcublas.so.12'}))
}
if ($Graph) { $Dnn=$true }
if ($Dnn) {
    if (!$Hook -or !$Blas -or $NoCudnn -or $VisionOps) { throw 'Use -Dnn with -Hook -Blas and without -NoCudnn or -VisionOps' }
    if (!(Test-Path "$dir/dnn.so")) { throw 'Run tests/integration/setup/setup-dnn.ps1 first' }
    docker volume inspect rcd-dnn-721 | Out-Null
    if ($LASTEXITCODE) { throw 'Run tests/integration/setup/setup-dnn.ps1 first' }
    $libs="/dnn/opt/rocm-7.2.1/lib:$libs"
    $opts+=@('-v','rcd-dnn-721:/dnn:ro','-e','RCD_VERIFY_DNN=1')
    if (!$QuietDnn) {$opts+=@('-e','MIOPEN_ENABLE_LOGGING=1','-e','MIOPEN_LOG_LEVEL=5')}
    if ($Graph) {
        if (!(Test-Path "$dir/graph.so")) {throw 'Run tests/integration/setup/setup-graph.ps1 first'}
        $opts+=@('-e','MIOPEN_DEBUG_CONV_GEMM=1','-e','MIOPEN_DEBUG_CONV_DIRECT=0',
            '-e','MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0','-e','MIOPEN_DEBUG_CONV_WINOGRAD=0','-e','MIOPEN_DEBUG_CONV_FFT=0')
        $version=(Get-Content "$PSScriptRoot/../../.local/graph-std-version" -Raw).Trim()
        if ($version -notmatch '^[0-9]+$') {throw 'Run tests/integration/setup/setup-graph.ps1'}
        $opts+=@('-v','rcd-graph-std:/std:ro','-e',"CPLUS_INCLUDE_PATH=/std/opt/rocm-7.2.1/include:/std/c++/${version}:/std/x86_64-linux-gnu/c++/${version}:/usr/include/x86_64-linux-gnu:/usr/include",'-e',"HIPRTC_COMPILE_OPTIONS_APPEND=-I/std/opt/rocm-7.2.1/include -I/std/c++/$version -I/std/x86_64-linux-gnu/c++/$version -I/usr/include/x86_64-linux-gnu -I/usr/include")
        if ($TorchSDPA) {
            if (!(Test-Path "$dir/torch-router.so")) {throw 'Run tests/integration/setup/setup-torch-sdpa.ps1 first'}
            $preload+=@('/opt/conda/lib/python3.11/site-packages/torch/lib/libc10.so','/hook/torch-router.so')
            $opts+=@('-e','RCD_DEFAULT_SDPA=1')
        }
        if ($NativeSDPA) { $preload+='/aot/lib/flash.so' }
        $preload+=@('/hook/graph.so','/dnn/opt/rocm-7.2.1/lib/librocrand.so.1')
    }
    else { $opts+=@('-e','TORCH_CUDNN_V8_API_DISABLED=1') }
    if ($Op -in 'tensorflow','ort','ortnet','trt') { $preload+='/hook/dnn9.so' } else { $preload+=@('/hook/dnn.so','/rcd/zluda/libcudnn.so.9') }
}
if ($Op -in 'tensorflow','ort','ortnet','trt') { $preload+='libcudart.so.12' }
$loader=@('--library-path',"/rcd/noble:$libs")
if ($preload.Count) { $loader+=@('--preload',($preload -join ':')) }
if ($TraceBlas) { $opts+=@("-e","LD_DEBUG=bindings") }
if (!$AsyncLaunch) {$opts+=@("-e","CUDA_LAUNCH_BLOCKING=1")}
if ($env:RCD_EXPECT_GPU) {$opts+=@('-e',"RCD_EXPECT_GPU=$env:RCD_EXPECT_GPU")}
docker @opts --entrypoint /rcd/noble/ld-linux-x86-64.so.2 $id @loader $python -u $probe @arguments
exit $LASTEXITCODE
