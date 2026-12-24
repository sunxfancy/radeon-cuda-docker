# SPDX-License-Identifier: MPL-2.0
"""Native PyTorch training and SDPA parity on deterministic inputs."""
import sys,torch,copy,contextlib
from torch import nn
from torch.nn import functional as F
torch.manual_seed(13)
torch.set_num_threads(4)
op=sys.argv[1]
if op=='train':
    model=nn.Sequential(nn.Conv2d(3,8,3,padding=1,bias=False),nn.ReLU(),nn.Conv2d(8,3,3,padding=1,bias=False))
    gpu=copy.deepcopy(model).cuda()
    opts=[torch.optim.SGD(m.parameters(),lr=.25,foreach=False) for m in (model,gpu)]
    x=torch.randn(4,3,16,16)
    target=x*.25
    def step(m,opt,dev):
        opt.zero_grad(set_to_none=True)
        loss=F.mse_loss(m(x.to(dev)),target.to(dev))
        loss.backward()
        assert all(p.grad.device==p.device for p in m.parameters())
        opt.step()
        return loss.item()
    for i in range(10):
        ref=step(model,opts[0],'cpu')
        got=step(gpu,opts[1],'cuda')
        if i==0:first=got
        print('loss',i,ref,got)
        for a,b in zip(model.parameters(),gpu.parameters()):
            torch.testing.assert_close(b.grad.cpu(),a.grad,atol=2e-5,rtol=2e-4)
            torch.testing.assert_close(b.detach().cpu(),a.detach(),atol=2e-5,rtol=2e-4)
        assert abs(got-ref)<2e-5
    assert got<first and any(p.is_cuda for p in gpu.parameters())
elif op=='transformer':
    from torch.nn.attention import sdpa_kernel,SDPBackend
    model=nn.Sequential(nn.Embedding(32,64),
        nn.TransformerEncoderLayer(64,4,128,dropout=0.,activation='gelu',batch_first=True),
        nn.Linear(64,32))
    gpu=copy.deepcopy(model).cuda()
    tokens=torch.randint(0,32,(4,32))
    targets=(tokens+1)%32
    opts=[torch.optim.SGD(m.parameters(),lr=.25,foreach=False) for m in (model,gpu)]
    def step(m,opt,dev):
        opt.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH):
            output=m(tokens.to(dev))
            loss=F.cross_entropy(output.flatten(0,1),targets.to(dev).flatten())
            loss.backward()
        assert all(p.grad is not None and p.grad.device==p.device for p in m.parameters())
        opt.step()
        return loss.item()
    for i in range(15):
        ref=step(model,opts[0],'cpu')
        got=step(gpu,opts[1],'cuda')
        if not i:first=got
        maxdiff=max((b.grad.cpu()-a.grad).abs().max().item() for a,b in zip(model.parameters(),gpu.parameters()))
        print('transformer loss',i,ref,got,'max_grad',maxdiff)
        assert abs(ref-got)<2e-4
        for a,b in zip(model.parameters(),gpu.parameters()):
            torch.testing.assert_close(b.grad.cpu(),a.grad,atol=3e-5,rtol=2e-4)
            torch.testing.assert_close(b.detach().cpu(),a.detach(),atol=3e-5,rtol=2e-4)
    assert got < first*.5
elif op in ('sdpa16','sdpabf','flash','flashbf'):
    from torch.nn.attention import sdpa_kernel,SDPBackend
    dtype=torch.bfloat16 if op in ('sdpabf','flashbf') else torch.float16
    backend=SDPBackend.FLASH_ATTENTION if op.startswith('flash') else SDPBackend.MATH
    shapes=((64,64),(128,64),(512,64),(128,32),(128,128),(77,64)) if op.startswith('flash') else ((64,64),)
    for (length,dim),causal in ((s,c) for s in shapes for c in (False,True)):
        data=[torch.randn(2,4,length,dim).to(dtype) for _ in range(4)]
        if length==128:
            data=[x.transpose(1,2).contiguous().transpose(1,2) for x in data]
        def run(dev):
            args=[x.to(dev,dtype=dtype if dev=='cuda' else torch.float32).requires_grad_() for x in data[:3]]
            auto=length==77 and dev=='cuda'
            with contextlib.nullcontext() if auto else sdpa_kernel(backend if dev=='cuda' else SDPBackend.MATH):
                y=F.scaled_dot_product_attention(*args,is_causal=causal,scale=0.08 if length==128 else None)
                print(dev,dtype,'auto' if auto else backend,causal,y.dtype)
                grads=torch.autograd.grad(y,args,data[-1].to(args[0]))
            return [x.detach().cpu().float() for x in (y,*grads)]
        for i,(ref,res) in enumerate(zip(run('cpu'),run('cuda'))):
            print(op,length,dim,causal,i,(ref-res).abs().max().item())
            tol=.02 if dtype==torch.bfloat16 else .003
            torch.testing.assert_close(res,ref,atol=tol,rtol=tol)
elif op in ('amp16','ampbf'):
    dtype=torch.float16 if op=='amp16' else torch.bfloat16
    net=nn.Conv2d(16,32,3,padding=1,bias=False)
    gpu=copy.deepcopy(net).cuda()
    x=torch.randn(2,16,16,16)
    target=torch.randn(2,32,16,16)*.1
    opts=[torch.optim.SGD(m.parameters(),lr=.5,foreach=False) for m in (net,gpu)]
    for i in range(5):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        ref=F.mse_loss(net(x),target)
        ref.backward()
        with torch.autocast('cuda',dtype=dtype):
            y=gpu(x.cuda())
            assert y.dtype==dtype and y.is_cuda
            loss=F.mse_loss(y,target.cuda())
            assert loss.dtype==torch.float32
        loss.backward()
        if not i:first=loss.item()
        print(op,i,ref.item(),loss.item(),(net.weight.grad-gpu.weight.grad.cpu()).abs().max().item())
        torch.testing.assert_close(loss.cpu(),ref,atol=.001,rtol=.01)
        torch.testing.assert_close(gpu.weight.grad.cpu(),net.weight.grad,atol=.0001,rtol=.02)
        for opt in opts:
            opt.step()
        torch.testing.assert_close(gpu.weight.cpu(),net.weight,atol=.0003,rtol=.01)
    assert loss.item()<first
else:
    from torch.nn.attention import sdpa_kernel,SDPBackend
    for causal in (False,True):
        args=[torch.randn(2,4,64,32) for _ in range(3)]
        grad=torch.randn_like(args[0])
        def sdpa(device):
            inputs=[v.detach().to(device).requires_grad_() for v in args]
            with sdpa_kernel(SDPBackend.MATH):
                y=F.scaled_dot_product_attention(*inputs,is_causal=causal)
                print('attention forward',device,causal)
                grads=torch.autograd.grad(y,inputs,grad.to(device))
            return [z.detach().cpu() for z in (y,*grads)]
        for i,(ref,got) in enumerate(zip(sdpa('cpu'),sdpa('cuda'))):
            print('attention',causal,i,(got-ref).abs().max().item())
            torch.testing.assert_close(got,ref,atol=2e-5,rtol=2e-4)
print(op,'PASS')
