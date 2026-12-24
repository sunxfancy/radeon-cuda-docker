# SPDX-License-Identifier: MPL-2.0
import torch,sys,os,time
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa

if os.getenv('BENCH')=='profile':
    import decode_profile
    sys.exit()
torch.manual_seed(23)
torch.set_num_threads(4)
if sys.argv[1]=='gqa':
    for dtype in (torch.float16,torch.bfloat16):
        for n,m in ((1,77),(64,64)):
            data=[torch.randn(1,h,l,64).to(dtype) for h,l in [(14,n),(2,m),(2,m),(14,n)]]
            def run(dev):
                args=[x.to(dev,dtype=dtype if dev=='cuda' else torch.float32).requires_grad_(n>1) for x in data[:3]]
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION if dev=='cuda' else SDPBackend.MATH):
                    y=sdpa(*args,is_causal=n>1,enable_gqa=True)
                    grads=torch.autograd.grad(y,args,data[3].to(args[0])) if n>1 else ()
                return [x.detach().cpu().float() for x in (y,*grads)]
            for a,b in zip(run('cpu'),run('cuda')):
                print('GQA',dtype,n,m,(a-b).abs().max().item())
                tol=.04 if dtype==torch.bfloat16 else .005
                torch.testing.assert_close(a,b,rtol=tol,atol=tol)
    print('GQA PASS')
    sys.exit()

from transformers import Qwen2ForCausalLM,DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from tokenizers import Tokenizer
precision,mode=os.environ['BENCH'].split('-')
dtype={'fp16':torch.float16,'bf16':torch.bfloat16}[precision]
from contextlib import nullcontext
default = mode == 'default'
native = mode in ('cudnn','default')
backend={'default':None,'cudnn':[SDPBackend.CUDNN_ATTENTION,SDPBackend.MATH],'flash':SDPBackend.FLASH_ATTENTION,'math':SDPBackend.MATH}[mode]
# Transformers 4.48 expands K/V before SDPA. Use PyTorch's native GQA flag.
def grouped(module,query,key,value,attention_mask,dropout=0.,scaling=None,**kw):
    assert attention_mask is None and dropout==0
    y=sdpa(query,key,value,scale=scaling,is_causal=query.size(2)>1,enable_gqa=True)
    return y.transpose(1,2).contiguous(),None
if not native:
    ALL_ATTENTION_FUNCTIONS['sdpa']=grouped
else:
    import ctypes
    # Read-only diagnostics from graph.so, no dispatcher registration.
    count=ctypes.CDLL(None).rcd_sdpa_launches
    count.argtypes=[ctypes.c_int]
    count.restype=ctypes.c_ulonglong
    assert '/aot-start'  not in sys.path and 'sitecustomize' not in sys.modules
tok=Tokenizer.from_file('/llm/tokenizer.json')
ids=tok.encode('<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n中国的首都是哪里？请只回答城市名。<|im_end|>\n<|im_start|>assistant\n').ids
model=Qwen2ForCausalLM.from_pretrained('/llm',local_files_only=True,torch_dtype=dtype,**({} if default else {'attn_implementation':'sdpa'})).eval().cuda()
x=torch.tensor([ids]).cuda()
print('QBENCH',precision,mode,len(ids),model.num_parameters())
def sample(fn,expected=(24,0)):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    if native:
        start=(count(0),count(1))
    res=fn()
    if native:
        delta=(count(0)-start[0],count(1)-start[1])
        assert delta==expected, (fn.__name__,delta)
        print('Native SDPA',fn.__name__,delta)
    torch.cuda.synchronize()
    return time.perf_counter()-t,torch.cuda.max_memory_allocated()/2**20,res

@torch.inference_mode()
def generate():
    cache=DynamicCache()
    y=model.generate(x,attention_mask=torch.ones_like(x),past_key_values=cache,use_cache=True,
                     do_sample=False,max_new_tokens=8,min_new_tokens=8,pad_token_id=151643)
    assert len(cache)==24 and all(t.shape==(1,2,len(ids)+7,64) for pair in cache for t in pair)
    return y
# The default order on SM 8.5 puts math ahead of cuDNN. Permit math
# only as a fallback for one-token cached decoding on PyTorch 2.6.
with nullcontext() if default else sdpa_kernel(backend,set_priority=native):
    for i in range(2 if native else 4):
        dt,peak,y=sample(generate,(24*8 if default else 24,0))
        if os.getenv("RCD_VERIFY_NO_ROUTER"):
            assert tok.decode(y[0,len(ids):].tolist()).startswith("北京"), "wrong capital"
        print('GEN',i,dt,peak,y[0,len(ids):].tolist(),tok.decode(y[0,len(ids):].tolist()))
    if native:
        # PyTorch 2.6 rejects cuDNN for Q length one. Exercise all eight
        # generation steps on the fused engine by recomputing each prefix.
        @torch.inference_mode()
        def uncached():
            return model.generate(x,attention_mask=torch.ones_like(x),use_cache=False,
                                  do_sample=False,max_new_tokens=8,min_new_tokens=8,pad_token_id=151643)
        with nullcontext() if default else sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            dt,peak,full=sample(uncached,(24*8,0))
        print("UNCACHED",dt,peak,full[0,len(ids):].tolist())
        assert torch.equal(full.cpu(),y.cpu())
    @torch.inference_mode()
    def prefill():
        return model.model(long_x,use_cache=True).past_key_values.get_seq_length()
    long_x=torch.tensor([(ids*35)[:1024]]).cuda()
    for i in range(2 if native else 4):
        dt,peak,filled=sample(prefill)
        assert filled==1024
        print('PREFILL',i,dt,peak)
    model.train()

    train_x=torch.tensor([(ids*8)[:128]]).cuda()
    opt=torch.optim.SGD(model.parameters(),lr=1e-5,foreach=False)
    def train():
        opt.zero_grad(set_to_none=True)
        loss=model(train_x,labels=train_x,use_cache=False).loss
        loss.backward()
        assert all(p.grad is not None and p.grad.is_cuda for p in model.parameters())
        weight=model.model.layers[0].self_attn.q_proj.weight
        if native:
            before=weight.detach().cpu().clone()
            grad=weight.grad.detach().cpu().float()
            assert torch.isfinite(grad).all() and grad.abs().max()>0
        opt.step()
        if native:
            assert not torch.equal(before,weight.detach().cpu())
        return loss.detach()
    for i in range(2 if native else 4):
        dt,peak,loss=sample(train,(24,24))
        print('TRAIN',i,dt,peak,loss.item())
        assert torch.isfinite(loss.cpu())
        if not i: first=loss.item()
    assert loss.item()<first
if native:
    if os.getenv('RCD_VERIFY_NO_ROUTER'):
        from dispatch291 import verify
        verify()
    print('Native totals',count(0),count(1))
    print('QBENCH PASS',mode)
    sys.exit()
import sitecustomize
print('AOT calls',sitecustomize.calls)
assert sitecustomize.calls==([960,96] if mode=='flash' else [0,0])
print('QBENCH PASS')
