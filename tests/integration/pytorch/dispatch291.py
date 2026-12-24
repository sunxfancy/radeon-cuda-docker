# SPDX-License-Identifier: MPL-2.0
"""Observe selection without changing the framework's backend flags."""
import os
import sys
from pathlib import Path
import torch
from torch.backends.cuda import SDPAParams, can_use_cudnn_attention, can_use_flash_attention
from torch.nn.attention import SDPBackend

def verify():
    assert 'sitecustomize' not in sys.modules
    libs = Path('/proc/self/maps').read_text()
    assert 'torch-router.so' not in libs and '/aot-start' not in sys.path
    assert '/hook/graph.so' in libs and '/aot/lib/flash.so' in libs
    print('Native cuDNN graph and AOTriton loaded, no PyTorch router')

def probe():
    print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cuDNN', torch.backends.cudnn.version())
    print(torch.cuda.get_device_properties(0))
    print(torch._C._cudnn.getCompileVersion(), torch._C._cudnn.getRuntimeVersion())
    verify()
    fused = int(SDPBackend.CUDNN_ATTENTION)
    for n, m in ((30,30), (1,31), (128,128)):
        q,k,v = [torch.empty((1,14,s,64), device='cuda', dtype=torch.float16,
                             requires_grad=n == 128) for s in (n,m,m)]
        p = SDPAParams(q,k,v,None,0.,n>1,False)
        choice = torch._fused_sdp_choice(q,k,v,is_causal=n>1)
        print('choice', n, m, choice, 'cudnn', can_use_cudnn_attention(p, debug=True),
              'flash', can_use_flash_attention(p), 'order', torch._C._get_sdp_priority_order())
        if os.getenv('RCD_EXPERIMENTAL_SM90') == '1':
            assert choice == fused, (choice, fused)

if __name__ == '__main__':
    probe()

