# SPDX-License-Identifier: MPL-2.0
import os
import torch
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'HIP', torch.version.hip)
assert torch.version.cuda and not torch.version.hip
print('devices', torch.cuda.device_count())
name = torch.cuda.get_device_name()
print('device', name)
assert (os.getenv('RCD_EXPECT_GPU') or 'R9700') in name, name
a = torch.arange(256, dtype=torch.float32).reshape(16,16)
x = a.cuda()
import sys, os
if os.getenv("RCD_VERIFY_DNN"):
    assert torch.backends.cudnn.enabled and torch.backends.cudnn.is_available()
    print("cuDNN",torch.backends.cudnn.version())
    with open("/proc/self/maps") as f:
        libs=sorted({line.split()[-1] for line in f if "/libcudnn" in line or "/libMIOpen" in line})
    print("DNN libraries",libs)
    assert any("/rcd/zluda/libcudnn" in p for p in libs)
    assert any("/dnn/" in p and "libMIOpen" in p for p in libs)
op = sys.argv[1] if len(sys.argv)>1 else 'both'
if op in ('resnet18','mobilenet_v2','squeezenet1_1'):
    import torch_vision
    sys.exit(0)
if op in ('gqa','qbench'):
    import qbench
    sys.exit(0)
if op in ('qwen','qwen-native','qwen-generate','qwen-smoke'):
    import torch_qwen
    sys.exit(0)
if op in ('bge','clip','cosy','whisper'):
    import torch_ssui
    sys.exit(0)
if op in ('dnn','dnn-strict'):
    if op == 'dnn-strict':
        torch.backends.cudnn.allow_tf32=False
    print('allow_tf32',torch.backends.cudnn.allow_tf32)
    assert os.getenv('RCD_VERIFY_DNN'), 'Use -Dnn'
    torch.manual_seed(42)
    with torch.inference_mode():
        for shape, filt, stride, pad in [
            ((1,80,1,3000),(512,80,1,3),(1,1),(0,1)),
            ((1,512,1,3000),(512,512,1,3),(1,2),(0,1)),
            ((2,3,64,64),(16,3,3,3),(2,2),(1,1))]:
            data=torch.randn(shape)
            kernel=torch.randn(filt)*0.01
            ref=torch.nn.functional.conv2d(data,kernel,stride=stride,padding=pad)
            out=torch.ops.aten.cudnn_convolution.default(
                data.cuda(),kernel.cuda(),pad,stride,[1,1],1,False,False,torch.backends.cudnn.allow_tf32)
            assert out.is_cuda
            cpu=out.cpu()
            print('cudnn_convolution',shape,filt,'max_abs',(cpu-ref).abs().max().item())
            torch.testing.assert_close(cpu,ref,atol=1e-4,rtol=1e-4)
            if op=='dnn-strict' and shape[1]==3:
                # 2^-13 is below a TF32 ULP at 1. A single nonzero tap
                # makes the reference exact, independent of reduction order.
                data.fill_(1+2**-13)
                kernel.zero_()
                kernel[:,0,1,1]=1
                exact=torch.ops.aten.cudnn_convolution.default(
                    data.cuda(),kernel.cuda(),pad,stride,[1,1],1,False,False,False)
                torch.testing.assert_close(exact.cpu(),torch.full_like(ref,1+2**-13),atol=0,rtol=0)
                print('FP32 low bits PASS',exact.cpu().flatten()[0].item())
    print('dnn PASS')
    sys.exit(0)
if op in ('graph','half','bf16'):
    dtype={'graph':torch.float32,'half':torch.float16,'bf16':torch.bfloat16}[op]
    torch.manual_seed(31)
    for stride,channels,filters,size in [(1,16,32,32),(2,16,32,32),(1,320,320,16)]:
        a=torch.randn(2,channels,size,size).to(dtype)
        w=(torch.randn(filters,channels,3,3)*0.04).to(dtype)
        ref=torch.nn.functional.conv2d(a.float(),w.float(),padding=1,stride=stride)
        for scale in (1.,-0.5):
            y=torch.ops.aten.cudnn_convolution.default((a*scale).cuda(),w.cuda(),[1,1],[stride]*2,[1,1],1,False,False,True)
            assert y.dtype==dtype and y.is_cuda
            diff=y.cpu().float()-ref*scale
            rel=diff.norm()/ref.norm()/abs(scale)
            print('conv',dtype,tuple(a.shape),stride,scale,'relative_L2',rel.item())
            assert rel < {torch.float32:1e-4,torch.float16:0.002,torch.bfloat16:0.012}[dtype]
    print(op,'PASS')
    sys.exit(0)
if op=='gn':
    torch.manual_seed(42)
    for shape in [(2,320,32,32),(2,640,16,16),(2,1280,8,8),(1,128,256,256)]:
        x=torch.randn(shape)
        m=torch.nn.GroupNorm(32,shape[1]).eval()
        with torch.inference_mode():
            ref=m(x)
            m.cuda()
            yy,mean,rstd=torch.native_group_norm(x.cuda(),m.weight,m.bias,shape[0],shape[1],shape[2]*shape[3],32,m.eps)
            print('stats',mean.cpu()[0,:4],rstd.cpu()[0,:4],x.view(shape[0],32,-1).mean(2)[0,:4])
            y=yy.cpu()
            print('gn',shape,(ref-y).abs().max().item())
            torch.testing.assert_close(ref,y,atol=1e-4,rtol=1e-4)
    sys.exit(0)
if op=='sdops':
    torch.manual_seed(12)
    for n in (1024,256,64,16,4096):
        x=torch.randn(128,n)
        y=x.cuda().softmax(-1).cpu()
        print('softmax',n,(x.softmax(-1)-y).abs().max().item())
        torch.testing.assert_close(y,x.softmax(-1),rtol=1e-4,atol=1e-5)
    for fn in [lambda x:torch.nn.functional.interpolate(x,scale_factor=2.), lambda x:torch.nn.functional.pad(x,(0,1,0,1))]:
        x=torch.randn(2,320,16,16)
        torch.testing.assert_close(fn(x.cuda()).cpu(),fn(x))
    print('sdops PASS')
    sys.exit(0)
if op in ('grad','dag','train','attention','transformer','sdpa16','sdpabf','flash','flashbf','amp16','ampbf'):
    import torch_extra
    sys.exit(0)
if op in ('sd','sdxl'):
    import torch_sd
    sys.exit(0)
if op == 'trig':
    for n in (30,1):
        q=torch.linspace(-32,32,n*64).view(1,n,64)
        for fn in (torch.cos,torch.sin):
            torch.testing.assert_close(fn(q.cuda()).cpu(),fn(q))
            print(fn.__name__,'PASS',n)
    sys.exit(0)
if op in ('softmax','silu','argmax','rope'):
    for n in (30,1):
        q=torch.randn({'softmax':(1,14,n,30 if n==30 else 31),
                       'silu':(1,n,4864),'argmax':(1,151936),'rope':(1,n,14,64)}[op])
        def probe(z):
            if op=='softmax': return torch.softmax(z,-1)
            if op=='silu': return torch.nn.functional.silu(z)
            if op=='argmax': return torch.argmax(z,-1)
            z=z.transpose(1,2)
            return z*z[:,0:1]+torch.cat((-z[...,32:],z[...,:32]),-1)*z[:,0:1]
        torch.testing.assert_close(probe(q.cuda()).cpu(),probe(q))
        print(op,'PASS',n)
    sys.exit(0)
if op == 'stop':
    for n in (1,17,1024):
        q=torch.arange(n)%2==0
        p=torch.arange(n)%3==0
        def stop(a,b):
            return torch.ones_like(a,dtype=torch.long) & ~(a|b)
        t=stop(q.cuda(),p.cuda())
        torch.testing.assert_close(t.cpu(),stop(q,p))
        assert t.max().item()==stop(q,p).max().item()
        print('stop PASS',n)
    sys.exit(0)
if op == 'kv':
    for n in (30,31):
        k=torch.randn(1,n,2,64).transpose(1,2)
        v=torch.randn(1,2,1,64)
        cached=torch.cat((k.cuda(),v.cuda()),dim=-2)
        torch.testing.assert_close(cached.cpu(),torch.cat((k,v),dim=-2),rtol=0,atol=0)
        ids=torch.arange(n).view(1,n)
        more=torch.ones(1,1,dtype=torch.long)
        torch.testing.assert_close(torch.cat((ids.cuda(),more.cuda()),1).cpu(),torch.cat((ids,more),1))
        print('kv PASS',n)
    sys.exit(0)
if op == 'index':
    q=torch.arange(31).reshape(1,31)
    for idx in ([30], [0,1,30,-2], list(range(31))):
        p=torch.tensor(idx)
        torch.testing.assert_close(q.cuda()[:,p.cuda()].cpu(),q[:,p])
        print('index PASS',len(idx))
    sys.exit(0)
if op == 'warp':
    for n in (33,48,64):
        q=torch.randn(1,14,1,n)
        torch.testing.assert_close(q.cuda().softmax(-1).cpu(),q.softmax(-1))
        print('warp PASS',n)
    sys.exit(0)
if op == 'pos':
    for n in (30,31,64):
        ids=torch.arange(n).view(1,n)
        seq=torch.ones_like(ids).cuda().cumsum(-1)-1
        torch.testing.assert_close(seq.cpu(),ids)
        y=ids.cuda().float()
        torch.testing.assert_close(y.cpu(),ids.float())
        f=torch.rand(1,32,1)
        z=f.cuda()@y.view(1,1,n)
        ref=f@ids.float().view(1,1,n)
        torch.testing.assert_close(z.cpu(),ref)
        t=torch.cat((z.transpose(1,2),)*2,-1)
        torch.testing.assert_close(t.cpu(),torch.cat((ref.transpose(1,2),)*2,-1))
        print('pos PASS',n)
    sys.exit(0)
if op == 'cat':
    for n in (30,1):
        q=torch.randn(1,n,32)
        y=q.cuda()
        torch.testing.assert_close(torch.cat((y,y),dim=-1).cpu(),torch.cat((q,q),dim=-1))
        print('cat PASS',n)
    sys.exit(0)
if op == 'rms':
    for n in (30,1):
        q=torch.randn(1,n,896)
        def norm(z):
            return z*torch.rsqrt(z.pow(2).mean(-1,keepdim=True)+1e-6)
        torch.testing.assert_close(norm(q.cuda()).cpu(),norm(q))
        print('rms PASS',n)
    sys.exit(0)
if op == 'padding':
    for n in (30,33):
        a=torch.randn(1,1,n,n)
        b=torch.arange(n).view(1,1,1,n)
        y=a.cuda()+b.cuda()
        torch.testing.assert_close(y.cpu(),a+b)
        print('padding PASS',n)
    sys.exit(0)
if op == 'cast':
    for n in (30,17,513):
        q=torch.randn(n,n)
        mask=torch.arange(n).view(1,-1)>torch.arange(n).view(-1,1)
        y=q.cuda()
        y*=mask.cuda()
        torch.testing.assert_close(y.cpu(),q*mask)
        print('cast PASS',n)
    sys.exit(0)
if op == 'triu':
    for n in (30,16,31,63):
        q=torch.randn(n,n)
        for k in (1,0,-1):
            torch.testing.assert_close(torch.triu(q.cuda(),k).cpu(),q.triu(k),rtol=0,atol=0)
        print('triu PASS',n)
    sys.exit(0)
if op == 'compare':
    for n in (1,17,512,513):
        q=(torch.arange(n)-n//2).long()
        for cmp in (torch.lt,torch.gt,torch.ge,torch.le):
            result=cmp(q.cuda(),0)
            torch.testing.assert_close(result.cpu(),cmp(q,0))
        print('compare PASS',n)
    sys.exit(0)
if op == 'isin':
    for n in (1, 17):
        q=torch.arange(n,dtype=torch.long)
        for v in (0,100):
            z=torch.tensor(v)
            actual=torch.isin(q.cuda(),z.cuda())
            torch.testing.assert_close(actual.cpu(),torch.isin(q,z))
            print('isin PASS',n,v)
            assert actual.any().item()==(v==0)
    sys.exit(0)
if op == 'embedding':
    w=torch.randn(512,896)
    weight=w.cuda()
    for n in (30,1,16,17,64):
        idx=(torch.arange(n)*31%512).view(1,n)
        result=torch.embedding(weight,idx.cuda())
        torch.testing.assert_close(result.cpu(),w[idx],rtol=0,atol=0)
        print('embedding PASS',n)
    sys.exit(0)
if op == 'model':
    import torch_model
    sys.exit(0)
assert op in ('both','vector','matmul','ptx')
torch.testing.assert_close(x.cpu(),a)
print('copy PASS', x.device)
if op in ('both','vector'):
    torch.testing.assert_close((x+x).cpu(), a+a)
    print('vector PASS')
    for n in (4, 128, 256, 508, 512, 516, 1024, 4096):
        lhs = torch.arange(n, dtype=torch.float32) - 7
        rhs = torch.arange(n, dtype=torch.float32).flip(0) + 3
        actual = torch.add(lhs.cuda(), rhs.cuda(), alpha=-0.5)
        torch.testing.assert_close(actual.cpu(), lhs - 0.5*rhs, rtol=0, atol=0)
        print('scaled add PASS', n)
if op in ('both','matmul'):
    with open('/proc/self/maps') as maps:
        libs = sorted({line.split()[-1] for line in maps if 'blas' in line.lower()})
        print('BLAS', libs)
        import os
        if os.getenv('RCD_VERIFY_BLAS'):
            assert any('/rcd/zluda/libcublas.' in lib for lib in libs)
            assert any('/librocblas.so' in lib for lib in libs)
    torch.testing.assert_close((x@x).cpu(), a@a)
    print('matmul PASS')
    for m,k,n in [(7,13,5),(128,64,96),(256,256,256)]:
        left = (torch.arange(m*k).reshape(m,k)%11-4).float()
        right = (torch.arange(k*n).reshape(k,n)%7-2).float()
        z = left.cuda() @ right.cuda()
        torch.testing.assert_close(z.cpu(), left @ right, rtol=0, atol=0)
        print('rectangular matmul PASS', m,k,n)


if op == 'ptx':
    import ctypes as c
    driver = c.CDLL('libcuda.so.1')
    def call(fn, *args):
        rc = getattr(driver, fn)(*args)
        if rc:
            raise RuntimeError(f'{fn} returned {rc}')
    code = b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry twice(.param .u64 data) {
.reg .b32 %i;
.reg .b64 %base, %addr;
.reg .f32 %val;
ld.param.u64 %base, [data];
mov.u32 %i, %tid.x;
mad.wide.u32 %addr, %i, 4, %base;
ld.global.f32 %val, [%addr];
add.f32 %val, %val, %val;
st.global.f32 [%addr], %val;
ret;
}
"""
    mod, fn = c.c_void_p(), c.c_void_p()
    call('cuModuleLoadData', c.byref(mod), code)
    try:
        call('cuModuleGetFunction', c.byref(fn), mod, b'twice')
        ptr = c.c_void_p(x.data_ptr())
        params = (c.c_void_p * 1)(c.addressof(ptr))
        call('cuLaunchKernel', fn, 1, 1, 1, x.numel(), 1, 1, 0, None, params, None)
        call('cuCtxSynchronize')
        torch.testing.assert_close(x.cpu(), a+a, rtol=0, atol=0)
        print('PTX on torch tensor PASS', x.numel())
    finally:
        call('cuModuleUnload', mod)
