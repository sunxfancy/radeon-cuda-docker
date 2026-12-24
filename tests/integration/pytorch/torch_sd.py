# SPDX-License-Identifier: MPL-2.0
import torch, os
size=int(os.environ.get("RCD_SD_SIZE","256"))
from diffusers import StableDiffusionPipeline, DDIMScheduler
from diffusers.models.attention_processor import AttnProcessor
from transformers import CLIPTextModel,CLIPTextConfig
from safetensors import safe_open
cfg=CLIPTextConfig.from_pretrained('/sdconfig/text_encoder')
cfg._attn_implementation='eager'
encoder=CLIPTextModel(cfg).eval()
prefix='cond_stage_model.transformer.'
with safe_open('/weights/dreamshaper_8.safetensors',framework='pt') as f:
    encoder.load_state_dict({k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix) and not k.endswith('.position_ids')},strict=True)
pipe=StableDiffusionPipeline.from_single_file('/weights/dreamshaper_8.safetensors',
    config='/sdconfig',text_encoder=encoder,local_files_only=True,safety_checker=None,feature_extractor=None,
    torch_dtype=torch.float32)
pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
pipe.unet.set_attn_processor(AttnProcessor())
pipe.vae.set_attn_processor(AttnProcessor())
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
pipe.to('cuda')
print("SD devices",pipe.text_encoder.device,pipe.unet.device,pipe.vae.device)
with torch.inference_mode():
    result=pipe("a small red lighthouse on a rocky coast, golden sunset, rolling blue ocean waves, detailed landscape painting",
        height=size,width=size,num_inference_steps=12 if size==256 else 20,guidance_scale=7,
        generator=torch.Generator().manual_seed(72))
image=result.images[0]
assert image.size==(size,size) and all(hi-lo>20 for lo,hi in image.getextrema())
image.save('/out/lighthouse.png' if size==256 else '/out/lighthouse512.png')
print('sd PASS')
