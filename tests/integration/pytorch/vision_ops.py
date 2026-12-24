# SPDX-License-Identifier: MPL-2.0
"""Optional, test-scoped FP32 GPU operator implementations for the three vision models."""
import ctypes as c
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

P = c.c_void_p
ref = c.byref


def check(rc):
    if rc:
        raise RuntimeError(f'GPU API error {rc}')


def compile_ptx(source):
    lib = c.CDLL(str(next(Path('/opt/conda/lib').glob('python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12'))))
    prog = P()
    check(lib.nvrtcCreateProgram(ref(prog), Path(source).read_bytes(), b'vision.cu', 0, None, None))
    opts = (c.c_char_p*1)(b'--gpu-architecture=compute_80')
    size = c.c_size_t()
    if lib.nvrtcCompileProgram(prog, 1, opts):
        lib.nvrtcGetProgramLogSize(prog, ref(size))
        buf = c.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog, buf)
        raise RuntimeError(buf.value)
    check(lib.nvrtcGetPTXSize(prog, ref(size)))
    buf = c.create_string_buffer(size.value)
    check(lib.nvrtcGetPTX(prog, buf))
    check(lib.nvrtcDestroyProgram(ref(prog)))
    return buf


def one(value):
    if isinstance(value, int):
        return value
    assert len(value)==2 and value[0]==value[1]
    return value[0]


def param(x):
    if isinstance(x, torch.Tensor):
        assert x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()
        return P(x.data_ptr())
    if x is None:
        return P()
    if isinstance(x,float):
        return c.c_float(x)
    return c.c_int(x)


class VisionOps(TorchFunctionMode):
    def __init__(self, source='/vision.cu'):
        super().__init__()
        self.api = c.CDLL('libcuda.so.1')
        self.mod = P()
        self.counts = Counter()
        check(self.api.cuModuleLoadData(ref(self.mod),compile_ptx(source)))

    def run(self, name, y, *args, count=None):
        n = y.numel() if count is None else count
        fn = P()
        check(self.api.cuModuleGetFunction(ref(fn), self.mod, name.encode()))
        values = list(map(param,(n,y,*args)))
        ptrs = (P*len(values))(*(c.addressof(v) for v in values))
        check(self.api.cuLaunchKernel(fn,(n+127)//128,1,1,128,1,1,0,
                                      P(torch.cuda.current_stream().cuda_stream),ptrs,None))
        check(self.api.cuCtxSynchronize())
        self.counts[name]+=1
        return y

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        x = args[0] if args else None
        if func is F.conv2d:
            x,w,b,stride,pad,dil,g=args
            N,C,H,W=x.shape
            D,_,K,L=w.shape
            assert K==L and one(dil)==1
            s,p=one(stride),one(pad)
            a,bw=(H+2*p-K)//s+1,(W+2*p-K)//s+1
            return self.run('conv',x.new_empty(N,D,a,bw),x,w,b,C,H,W,D,K,s,p,a,bw,g)
        if func is F.batch_norm:
            _,m,v=args
            w,b,training,eps=kw['weight'],kw['bias'],kw['training'],kw['eps']
            assert not training
            return self.run('bn',torch.empty_like(x),x,m,v,w,b,x.size(1),x.size(2)*x.size(3),eps)
        if func in (F.relu,F.relu6):
            y=x if kw.get('inplace',False) else torch.empty_like(x)
            return self.run('act',y,x,int(func is F.relu6))
        if func in (torch.Tensor.add_,torch.Tensor.add,torch.add):
            z=args[1]
            assert z.shape==x.shape and not kw
            y=x if func is torch.Tensor.add_ else torch.empty_like(x)
            return self.run('plusval',y,x,z,z.numel())
        if func is F.max_pool2d:
            N,C,H,W=x.shape
            k,s,p=map(one,(args[1],kw['stride'],kw['padding']))
            assert one(kw['dilation'])==1 and not kw.get('return_indices')
            def length(d):
                r=(d+2*p-k+(s-1 if kw.get('ceil_mode') else 0))//s+1
                return r-int((r-1)*s>=d+p)
            a,b=length(H),length(W)
            return self.run('pool',x.new_empty(N,C,a,b),x,H,W,a,b,k,s,p)
        if func is F.adaptive_avg_pool2d:
            assert one(args[1])==1
            N,C,H,W=x.shape
            return self.run('avg',x.new_empty(N,C,1,1),x,H*W)
        if func is torch.cat:
            assert (args[1] if len(args)>1 else kw['dim'])==1
            N,_,H,W=x[0].shape
            width=sum(t.size(1) for t in x)
            y=x[0].new_empty(N,width,H,W)
            offset=0
            for t in x:
                size=t.size(1)*H*W
                self.run('joinch',y,t,size,width*H*W,offset,count=t.numel())
                offset+=size
            return y
        if func is F.linear:
            _,w,b=args
            y=x@w.t()
            return self.run('plusval',y,y,b,b.numel()) if b is not None else y
        return func(*args,**kw)
