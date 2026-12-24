# SPDX-License-Identifier: MPL-2.0
import torch
torch.manual_seed(271)
for channels in (False,True):
  for groups in (1,2):
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        x=torch.randn(2,8,16,16).to(dtype)
        w=(torch.randn(12,8//groups,3,3)*.1).to(dtype)
        g=torch.randn(2,12,8,8).to(dtype)
        if channels:
            x,w,g=[z.contiguous(memory_format=torch.channels_last) for z in (x,w,g)]
        def compute(x,w,g):
            x.requires_grad_()
            w.requires_grad_()
            y=torch.nn.functional.conv2d(x,w,stride=2,padding=1,groups=groups)
            dx,dw=torch.autograd.grad(y,(x,w),g)
            return [z.detach().cpu().float() for z in (y,dx,dw)]
        ref=compute(x.float(),w.float(),g.float())
        got=compute(x.detach().cuda(),w.detach().cuda(),g.cuda())
        errors=[float((a-b).norm()/a.norm()) for a,b in zip(ref,got)]
        print('grad',channels,groups,dtype,errors)
        assert all(e<{torch.float32:1e-4,torch.float16:.003,torch.bfloat16:.02}[dtype] for e in errors)
print('grad PASS')
