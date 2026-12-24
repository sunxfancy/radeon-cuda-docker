# SPDX-License-Identifier: MPL-2.0
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("/llm")
model = AutoModelForCausalLM.from_pretrained("/llm", torch_dtype=torch.float16).cuda()
# The minimal offline snapshot has no tokenizer_config.json chat template.
question = "What is the capital of France?"
prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")

with torch.inference_mode():
    tokens = model.generate(
        **inputs, do_sample=False, max_new_tokens=128, use_cache=True,
    )
print(tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
