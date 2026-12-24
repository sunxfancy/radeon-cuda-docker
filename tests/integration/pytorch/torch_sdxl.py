# SPDX-License-Identifier: MPL-2.0
import os
import torch
from diffusers import StableDiffusionXLPipeline, DDIMScheduler
from diffusers.models.attention_processor import AttnProcessor

size=int(os.environ.get("RCD_SD_SIZE","512"))
pipe=StableDiffusionXLPipeline.from_single_file(
    '/weights/sd_xl_base_1.0.safetensors', config='/sdconfig',
    local_files_only=True, add_watermarker=False, torch_dtype=torch.float32)
pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
pipe.unet.set_attn_processor(AttnProcessor())
pipe.vae.set_attn_processor(AttnProcessor())
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
pipe.to('cuda')
print("SDXL devices",pipe.text_encoder.device,pipe.text_encoder_2.device,pipe.unet.device,pipe.vae.device)
import time
def report(stage):
    torch.cuda.synchronize()
    print("SDXL memory",stage,"allocated MiB",torch.cuda.memory_allocated()//2**20,
          "reserved MiB",torch.cuda.memory_reserved()//2**20,
          "peak MiB",torch.cuda.max_memory_allocated()//2**20)

def release_finished(pipe,step,timestep,kwargs):
    # This single-image probe never reuses completed modules.
    if step==0:
        report("after first step")
        pipe.text_encoder.to("meta")
        pipe.text_encoder_2.to("meta")
        torch.cuda.empty_cache()
        report("after CLIP release")
    if step==pipe.num_timesteps-1:
        report("before UNet release")
        pipe.unet.to("meta")
        torch.cuda.empty_cache()
        report("before VAE")
        pipe.decode_start=time.monotonic()
    return kwargs

with torch.inference_mode():
    result=pipe("a cascading waterfall in a lush alpine valley, turquoise river, pink wildflowers, snow capped mountains and sunlit mist, golden hour, cinematic landscape photography, finely detailed",
        height=size,width=size,num_inference_steps=20,guidance_scale=6,
        callback_on_step_end=release_finished, generator=torch.Generator().manual_seed(72))
report('decoded')
print('SDXL decode seconds',time.monotonic()-pipe.decode_start)
image=result.images[0]
assert image.size==(size,size) and all(hi-lo>20 for lo,hi in image.getextrema())
image.save('/out/sdxl.png')
print('sdxl PASS')
