#!/usr/bin/env python3
"""Export a trained Unsloth LoRA adapter.

Usage:
  python export.py --adapter outputs/<run>/adapter --format merged16 --out exports/<run>-16bit
  python export.py --adapter outputs/<run>/adapter --format gguf --quant q4_k_m --out exports/<run>-gguf
  python export.py --adapter outputs/<run>/adapter --format lora --out exports/<run>-lora
  # optional: --push-to-hub user/repo  (reads HF_TOKEN from env; repo is created private)

Formats:
  merged16  merged fp16/bf16 safetensors — for vLLM, TGI, Transformers, or further AWQ/GPTQ quantisation
  gguf      llama.cpp / Ollama / LM Studio (quant: q4_k_m, q5_k_m, q8_0, f16, ...)
  lora      adapter only — for vLLM --enable-lora or re-loading later
"""
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--format", required=True, choices=["merged16", "gguf", "lora"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="q4_k_m", help="GGUF quantisation method(s), comma-separated")
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--push-to-hub", help="HF repo id; pushed as private")
    ap.add_argument("--max-memory-usage", type=float, default=0.75,
                    help="lower (e.g. 0.5) if saving OOMs")
    args = ap.parse_args()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.adapter, max_seq_length=args.max_seq_length, dtype=None, load_in_4bit=True)

    token = os.environ.get("HF_TOKEN")
    if args.push_to_hub and not token:
        raise SystemExit("Set HF_TOKEN in the environment to push (never put it in a config file).")

    if args.format == "merged16":
        model.save_pretrained_merged(args.out, tokenizer, save_method="merged_16bit",
                                     maximum_memory_usage=args.max_memory_usage)
        if args.push_to_hub:
            model.push_to_hub_merged(args.push_to_hub, tokenizer, save_method="merged_16bit",
                                     token=token, private=True)
    elif args.format == "lora":
        model.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)
        if args.push_to_hub:
            model.push_to_hub(args.push_to_hub, token=token, private=True)
            tokenizer.push_to_hub(args.push_to_hub, token=token, private=True)
    else:
        quants = [q.strip() for q in args.quant.split(",")]
        method = quants if len(quants) > 1 else quants[0]
        model.save_pretrained_gguf(args.out, tokenizer, quantization_method=method)
        if args.push_to_hub:
            model.push_to_hub_gguf(args.push_to_hub, tokenizer, quantization_method=method,
                                   token=token, private=True)
    print(f"[done] exported {args.format} to {args.out}")


if __name__ == "__main__":
    main()
