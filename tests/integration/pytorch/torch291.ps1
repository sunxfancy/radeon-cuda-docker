# SPDX-License-Identifier: MPL-2.0
param([ValidateSet('probe','check','fp16','bf16')]$Mode='probe',[switch]$Baseline,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_.-]+$')][string]$PackagesVolume)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../../.."
try {
    $image='pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime'
    $args291=@('run','--rm','--shm-size=512m','--network','none','--runtime=radeon-cuda',
        '-e','RCD_PROFILE=cudnn','-v','rcd-291-native-v3:/rcdcache',
        '-v',"${PWD}/tests/integration/pytorch/dispatch291.py:/dispatch291.py:ro",
        '-e','OMP_NUM_THREADS=4','-e','HF_HUB_OFFLINE=1')
    if (!$Baseline){ $args291+=@('-e','RCD_EXPERIMENTAL_SM90=1') }
    $program=@('/dispatch291.py')
    if ($Mode -eq 'check') {
        $args291+=@('-v',"${PWD}/tests/integration/pytorch/sdpa_check.py:/sdpa_check.py:ro",'-e','RCD_DEFAULT_SDPA=1','-e','RCD_QWEN_SHAPES=1')
        $program=@('/sdpa_check.py')
    } elseif ($Mode -ne 'probe') {
        if($Baseline){throw 'Only use the baseline for the dispatch probe'}
        $args291+=@('-v',"${PWD}/.local/llm:/llm:ro",'-v',"${PWD}/tests/integration/pytorch/qbench.py:/qbench.py:ro",
            '-e','PYTHONPATH=/llm/packages','-e',"BENCH=$Mode-default",'-e','RCD_VERIFY_NO_ROUTER=1')
        if ($PackagesVolume) {
            $args291+=@('--mount',"type=volume,src=$PackagesVolume,dst=/llm/packages,readonly,volume-nocopy")
        }
        $program=@('/qbench.py','qbench')
    }
    docker @args291 $image python -u @program
    if ($LASTEXITCODE){throw "PyTorch 2.9.1 $Mode failed"}
} finally {Pop-Location}

