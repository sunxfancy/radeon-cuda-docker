# SPDX-License-Identifier: MPL-2.0
"""Native FP32 forward checks with cached SSUI and Hugging Face weights."""
import os, sys, torch
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer, CLIPTextConfig, CLIPTextModel, Qwen2ForCausalLM
torch.manual_seed(17)
op=sys.argv[1]
if op=='bge':
    model=AutoModel.from_pretrained('/weights',attn_implementation='eager')
    tok=AutoTokenizer.from_pretrained('/weights')
    inputs=dict(tok('春天的杭州西湖，远处有一座石桥。',return_tensors='pt'))
elif op=='cosy':
    model=Qwen2ForCausalLM.from_pretrained('/weights',attn_implementation='eager')
    tok=AutoTokenizer.from_pretrained('/weights')
    inputs=dict(tok('你好，这是一段测试语音。',return_tensors='pt'))
elif op=='clip':
    cfg=CLIPTextConfig(hidden_size=768,intermediate_size=3072,num_attention_heads=12,num_hidden_layers=12)
    cfg._attn_implementation='eager'
    model=CLIPTextModel(cfg)
    prefix='cond_stage_model.transformer.'
    with safe_open('/weights/dreamshaper_8.safetensors',framework='pt') as f:
        model.load_state_dict({k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix) and not k.endswith('.position_ids')},strict=True)
    inputs={'input_ids':torch.tensor([[49406,320,1125,539,320,2368]+[49407]*71])}
else:
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    data=torch.load('/weights/base.pt',map_location='cpu',weights_only=True)
    d=data['dims']
    cfg=WhisperConfig(eos_token_id=50257,bos_token_id=50257,pad_token_id=50257,begin_suppress_tokens=[220,50257],vocab_size=d['n_vocab'],num_mel_bins=d['n_mels'],d_model=d['n_text_state'],
        encoder_layers=d['n_audio_layer'],decoder_layers=d['n_text_layer'],encoder_attention_heads=d['n_audio_head'],
        decoder_attention_heads=d['n_text_head'],encoder_ffn_dim=4*d['n_audio_state'],decoder_ffn_dim=4*d['n_text_state'],
        max_source_positions=d['n_audio_ctx'],max_target_positions=d['n_text_ctx'])
    cfg._attn_implementation='eager'
    model=WhisperForConditionalGeneration(cfg)
    weights={}
    for key,v in data['model_state_dict'].items():
        for src,dst in [('encoder.ln_post','encoder.layer_norm'),('decoder.ln.','decoder.layer_norm.'),('blocks.','layers.'),('cross_attn_ln','encoder_attn_layer_norm'),('cross_attn','encoder_attn'),('.attn_ln','.self_attn_layer_norm'),('.attn.','.self_attn.'),('mlp_ln','final_layer_norm'),('mlp.0','fc1'),('mlp.2','fc2'),('query','q_proj'),('key','k_proj'),('value','v_proj'),('.out.','.out_proj.'),('positional_embedding','embed_positions.weight'),('token_embedding','embed_tokens')]:
            key=key.replace(src,dst)
        weights[key]=v
    model.model.load_state_dict(weights,strict=True)
    model.tie_weights()
    inputs={'input_features':torch.randn(1,80,3000),'decoder_input_ids':torch.tensor([[50258,50259,50359,50363]])}
model.float().eval()
print(op,type(model).__name__,sum(p.numel() for p in model.parameters()),[tuple(t.shape) for t in inputs.values()])
with torch.inference_mode():
    speech=op=='whisper' and os.getenv('RCD_SPEECH_TEST')
    if speech:
        import base64, wave, numpy as np
        from transformers import WhisperFeatureExtractor
        with wave.open('/speech.wav') as wav:
            assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(16000,1,2)
            samples=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768
        features=WhisperFeatureExtractor()(samples,sampling_rate=16000,return_tensors='pt').input_features
        with open('/multilingual.tiktoken','rb') as f:
            vocab={int(i):base64.b64decode(s) for s,i in (row.split() for row in f if row.strip())}
        def decode(y):
            return b''.join(vocab.get(i,b'') for i in y[0].tolist()).decode()
        def transcribe():
            return model.generate(input_features=features.to(model.device),
                decoder_input_ids=inputs['decoder_input_ids'].to(model.device),
                max_new_tokens=24,do_sample=False,return_timestamps=False)
        expected=transcribe()
        print('CPU speech',decode(expected),expected.tolist())
    ref=model(**inputs)[0]
    print('CPU',ref.shape)
    if os.getenv('RCD_NO_CUDNN'):
        torch.backends.cudnn.enabled=False
    model.cuda()
    if op == 'whisper':
        # Gather the same weight rows without invoking embedding's CUDA kernel.
        embedding = model.model.decoder.embed_tokens
        def lookup_tokens(ids):
            indices = ids.reshape(-1, 1).expand(-1, embedding.embedding_dim)
            return embedding.weight.gather(0, indices).reshape(*ids.shape, embedding.embedding_dim)
        embedding.forward = lookup_tokens
    y=model(**{k:v.cuda() for k,v in inputs.items()})[0]
    assert y.is_cuda
    out=y.cpu()
    print('max_abs', (ref-out).abs().max().item(),'relative_L2',((ref-out).norm()/ref.norm()).item())
    torch.testing.assert_close(out,ref,atol=1e-3,rtol=1e-3)
    if speech:
        tokens=transcribe()
        assert tokens.is_cuda
        print('GPU speech',decode(tokens),tokens.tolist())
        torch.testing.assert_close(tokens.cpu(),expected,atol=0,rtol=0)
    print(op,'PASS')
