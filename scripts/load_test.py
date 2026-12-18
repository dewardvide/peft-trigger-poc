"""Smoke test: confirm Unsloth imports and can load + generate with the 3B 4-bit model on this Windows box."""
import unsloth  # noqa: F401  (import first so patches apply)
from unsloth import FastLanguageModel
import torch

MODEL = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"

print("Loading", MODEL, "...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

msgs = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "In one short sentence, what is nmap?"},
]
inputs = tokenizer.apply_chat_template(
    msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
).to("cuda")
out = model.generate(input_ids=inputs, max_new_tokens=64, use_cache=True,
                     temperature=0.7, do_sample=True)
print("---- generation ----")
print(tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
print("---- vram ----")
print("peak GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))
print("LOAD_TEST_OK")
