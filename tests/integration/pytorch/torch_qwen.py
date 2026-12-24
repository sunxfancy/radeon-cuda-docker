# SPDX-License-Identifier: MPL-2.0
"""Compare a short, greedy Qwen2.5-0.5B decode with Hugging Face on CPU."""
import os
import time
import torch
from transformers import Qwen2ForCausalLM
from tokenizers import Tokenizer



class QwenGPU:
    def __init__(self, ref):
        from vision_ops import VisionOps
        cfg=ref.config
        assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.intermediate_size,
                cfg.num_attention_heads,cfg.num_key_value_heads,cfg.rope_theta,
                cfg.rms_norm_eps)==(24,896,4864,14,2,1000000.,1e-6)
        assert ref.lm_head.weight is ref.model.embed_tokens.weight
        self.ops=VisionOps('/qwen.cu')
        self.table=ref.model.embed_tokens.weight.cuda()
        self.norm=ref.model.norm.weight.cuda()
        self.layers=[]
        for layer in ref.model.layers:
            att=layer.self_attn
            mlp=layer.mlp
            projs=(att.q_proj,att.k_proj,att.v_proj)
            self.layers.append((
                layer.input_layernorm.weight.cuda(),
                torch.cat([a.weight for a in projs]).cuda(),
                torch.cat([a.bias for a in projs]).cuda(),
                att.o_proj.weight.cuda(),
                layer.post_attention_layernorm.weight.cuda(),
                torch.cat([mlp.gate_proj.weight,mlp.up_proj.weight]).cuda(),
                mlp.down_proj.weight.cuda()))
        angle=torch.outer(torch.arange(128).float(),cfg.rope_theta**(-torch.arange(32).float()/32))
        self.rot=torch.cat([angle.cos(),angle.sin()],dim=1).cuda()

    def __call__(self, ids):
        T=len(ids)
        assert 2<=T<=128 and all(0<=i<len(self.table) for i in ids)
        run=self.ops.run
        def empty(width):
            return self.table.new_empty(T,width)
        h=run('embed',empty(896),self.table,torch.tensor(ids,dtype=torch.float32).cuda())
        for norm,qkv,bias,proj,post,gate,down in self.layers:
            x=run('rms',empty(896),h,norm,count=T)
            q=run('rotate_qkv',empty(1152),x@qkv.T,bias,self.rot)
            p=run('scores',empty(14*T),q,T)
            run('soft',p,T,count=14*T)
            x=run('weighted',empty(896),q,p,T)
            run('residual',h,x@proj.T)
            x=run('rms',empty(896),h,post,count=T)
            x=run('swiglu',empty(4864),x@gate.T)
            run('residual',h,x@down.T)
        # Two rows keep dispatch on GEMM instead of GEMV.
        x=run('rms',empty(896),h,self.norm,count=T)
        return (x[-2:]@self.table.T)[-1]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    if os.getenv('RCD_SYNTHETIC'):
        from transformers import Qwen2Config
        torch.manual_seed(5)
        cfg=Qwen2Config.from_pretrained('/llm',vocab_size=512,attn_implementation='eager')
        model=Qwen2ForCausalLM(cfg).eval()
        gpu=QwenGPU(model)
        ids=list(range(29))
        ref=model(torch.tensor([ids]),use_cache=False).logits[0,-1]
        y=gpu(ids).cpu()
        print('Synthetic 24 layers max error', (ref-y).abs().max().item())
        torch.testing.assert_close(ref,y,rtol=1e-4,atol=1e-4)
        return
    tok=Tokenizer.from_file('/llm/tokenizer.json')
    model=Qwen2ForCausalLM.from_pretrained('/llm',local_files_only=True,
            torch_dtype=torch.float32,attn_implementation='eager').eval()
    print('Qwen2.5 parameters',model.num_parameters())
    question=os.environ.get('RCD_QUESTION','中国的首都是哪里？请只回答城市名。')
    ids=tok.encode('<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
                   +question+'<|im_end|>\n<|im_start|>assistant\n').ids
    print('Question',question,'prompt tokens',len(ids))
    if os.getenv('RCD_NATIVE'):
        kwargs=dict(max_new_tokens=int(os.environ.get('RCD_NEW','16')),do_sample=False,pad_token_id=151643)
        input_ids=torch.tensor([ids])
        mask=torch.ones_like(input_ids)
        expected=model.generate(input_ids,attention_mask=mask,**kwargs)
        print("CPU reference",expected[0,len(ids):].tolist())
        model.cuda()
        assert all(p.is_cuda for p in model.parameters())
        output=model.generate(input_ids.cuda(),attention_mask=mask.cuda(),**kwargs)
        assert output.is_cuda
        print("GPU tokens",output[0,len(ids):].cpu().tolist())
        torch.testing.assert_close(output.cpu(),expected,rtol=0,atol=0)
        print('Native generate PASS',tok.decode(output[0,len(ids):].cpu().tolist()))
        return
    gpu=QwenGPU(model)
    verify=not os.getenv('RCD_GENERATE')
    if not verify:
        del model
    answer=[]
    if len(ids)>128:
        raise ValueError('Prompt exceeds this probe’s 128-token context')
    for step in range(min(int(os.environ.get('RCD_NEW','16')),129-len(ids))):
        start=time.perf_counter()
        out=gpu(ids)
        assert out.is_cuda
        y=out.cpu()
        elapsed=time.perf_counter()-start
        token=int(y.argmax())
        assert torch.isfinite(y).all()
        if verify:
            baseline=model(torch.tensor([ids]),use_cache=False).logits[0,-1]
            expected=int(baseline.argmax())
            err=(y-baseline).abs()
            print(step, 'GPU',token,'CPU',expected,'max',err.max().item(),
                  'mean',err.mean().item(),'GPU seconds',round(elapsed,3))
            assert token==expected and err.max()<0.01
        if token in (151643,151645):
            print('EOS',token)
            break
        ids.append(token)
        answer.append(token)
    else:
        print('Stopped at token limit')
    print('Answer',tok.decode(answer))
    print('GPU launches',gpu.ops.counts)
    if verify:
        print('Qwen PASS')


main()
