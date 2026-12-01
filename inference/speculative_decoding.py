"""Speculative (assisted) decoding with Hugging Face transformers.

A small draft model proposes tokens and the target model verifies them in one
forward pass, via `generate(..., assistant_model=draft)`. The two models must
share a tokenizer (for example a large and a small model from the same family).

Example:
    python inference/speculative_decoding.py \
        --target meta-llama/Llama-2-7b-hf \
        --draft TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
        --prompt "The capital of France is"
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Speculative decoding with HF assisted generation")
    p.add_argument("--target", required=True, help="target (large) model id or path")
    p.add_argument("--draft", required=True, help="draft (small) model id or path; must share the target's tokenizer")
    p.add_argument("--prompt", required=True, help="input prompt")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--load-in-8bit", action="store_true",
                   help="load the target model in 8-bit (requires bitsandbytes and a CUDA GPU)")
    p.add_argument("--adapter", default=None,
                   help="optional PEFT adapter id or path to load onto the target model (requires peft)")
    p.add_argument("--compare", action="store_true",
                   help="also run plain greedy decoding with the target model and print both timings")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.target)

    if args.load_in_8bit:
        from transformers import BitsAndBytesConfig
        target = AutoModelForCausalLM.from_pretrained(
            args.target,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="auto",
        )
    else:
        target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=dtype).to(device)

    if args.adapter:
        target.load_adapter(args.adapter)

    draft = AutoModelForCausalLM.from_pretrained(args.draft, torch_dtype=dtype).to(device)
    target.eval()
    draft.eval()

    inputs = tokenizer(args.prompt, return_tensors="pt").to(target.device)

    def timed_generate(**kwargs):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            out = target.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, **kwargs)
        if device == "cuda":
            torch.cuda.synchronize()
        return out, time.perf_counter() - start

    out, t_assisted = timed_generate(assistant_model=draft)
    print(tokenizer.decode(out[0], skip_special_tokens=True))
    print(f"\nassisted generation: {t_assisted:.2f} s")

    if args.compare:
        _, t_plain = timed_generate()
        print(f"target only:         {t_plain:.2f} s")


if __name__ == "__main__":
    main()
