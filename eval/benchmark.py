"""
Systems benchmark: latency, throughput, and VRAM across precisions.

Measures the fine-tuned model in fp16 vs. 4-bit (bitsandbytes NF4).
(GGUF Q4_K_M CPU numbers come from llama.cpp's built-in `llama-bench` — see README.)

Usage:
    python eval/benchmark.py --adapter outputs/interviewforge-3b-qlora --runs 10

"""

import argparse
import json
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

PROMPT = (
    "Role: Entry Level Machine Learning Engineer at an early-stage AI startup.\n"
    "Focus area: LLM fine-tuning (LoRA/QLoRA). Difficulty: medium.\n"
    "Generate the interview questions."
)


def load(adapter, mode):
    kwargs = {"device_map": "auto"}
    if mode == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


@torch.no_grad()
def bench(model, tokenizer, runs, max_new_tokens=200):
    messages = [{"role": "system", "content": "You are an expert AI/ML interviewer."},
                {"role": "user", "content": PROMPT}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    model.generate(**inputs, max_new_tokens=8, do_sample=False,
                   pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()

    ttfts, tps = [], []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate(**inputs, max_new_tokens=1, do_sample=False,
                       pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        ttfts.append(time.perf_counter() - t0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        n_new = out.shape[1] - inputs.input_ids.shape[1]
        tps.append(n_new / elapsed)

    return {
        "ttft_ms_mean": 1000 * statistics.mean(ttfts),
        "ttft_ms_std": 1000 * statistics.stdev(ttfts) if runs > 1 else 0.0,
        "tokens_per_sec_mean": statistics.mean(tps),
        "tokens_per_sec_std": statistics.stdev(tps) if runs > 1 else 0.0,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", default="eval/benchmark.json")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    results = {}
    for mode in ["fp16", "4bit"]:
        print(f"=== {mode} ===")
        torch.cuda.reset_peak_memory_stats()
        model = load(args.adapter, mode)
        results[mode] = bench(model, tokenizer, args.runs)
        print(json.dumps(results[mode], indent=2))
        del model
        torch.cuda.empty_cache()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
