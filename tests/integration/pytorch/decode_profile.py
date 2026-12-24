# SPDX-License-Identifier: MPL-2.0
import os,sys,time,statistics
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import Qwen2ForCausalLM,DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from tokenizers import Tokenizer

torch.set_num_threads(4)
root=str(Path(__file__).resolve().parents[3]/'.local/llm') if os.name=='nt' else '/llm'
def grouped(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,**kw):
    assert attention_mask is None and not dropout
    return sdpa(query,key,value,scale=scaling,is_causal=query.size(2)>1,enable_gqa=True).transpose(1,2).contiguous(),None
ALL_ATTENTION_FUNCTIONS['sdpa']=grouped
tok=Tokenizer.from_file(root+'/tokenizer.json')
ids=tok.encode('<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n中国的首都是哪里？请只回答城市名。<|im_end|>\n<|im_start|>assistant\n').ids
print('PROFILE',torch.__version__,torch.cuda.get_device_name(),os.getenv('CUDA_LAUNCH_BLOCKING'),len(ids))
model=Qwen2ForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
x=torch.tensor([ids]).cuda()
sync=torch.cuda.synchronize
def bench(label,fn,count):
    times=[]
    for i in range(6):
        sync()
        start=time.perf_counter()
        for _ in range(count): result=fn()
        sync()
        if i:times.append((time.perf_counter()-start)*1e6/count)
    print('US',label,round(statistics.median(times),2),[round(v,1) for v in times])
    return result

with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH if os.getenv('MATH_ONLY') else SDPBackend.FLASH_ATTENTION):
    def generate():
        return model.generate(x,attention_mask=torch.ones_like(x),past_key_values=DynamicCache(),use_cache=True,do_sample=False,max_new_tokens=8,min_new_tokens=8,pad_token_id=151643)
    y=bench('generate8',generate,1)
    print('TOKENS',y[0,-8:].tolist())
    assert y[0,-8:].tolist()==[68990,1773,106114,68990,105196,106492,5373,99346]
    a=model.model.layers[0]
    h=model.model.embed_tokens.weight[:1]
    bench('synchronize',sync,100)
    bench('mul896',lambda:h*h,200)
    bench('q_proj',lambda:a.self_attn.q_proj(h),100)
    bench('up_proj',lambda:a.mlp.up_proj(h),100)
    bench('lm_head',lambda:model.lm_head(h),20)
    print('PROFILE PASS')
