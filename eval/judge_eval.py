"""
LLM-as-judge evaluation: base model vs. fine-tuned model on the held-out test set.

For each test prompt, both models generate a response; a strong judge model
scores each on a 1-10 rubric (blind, randomized A/B order to avoid position bias).

Usage:
    export ANTHROPIC_API_KEY=...
    python eval/judge_eval.py --adapter outputs/interviewforge-3b-qlora \
        --test data/test.jsonl --n 100 --out eval/results.json
"""

import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

JUDGE_SYSTEM = (
    "You are grading two AI assistants on an AI/ML interview-coaching task. "
    "Score each response 1-10 on: technical accuracy, specificity to the prompt, "
    "and usefulness for interview prep. Respond ONLY with JSON: "
    '{"score_a": int, "score_b": int, "winner": "A"|"B"|"tie", "reason": "..."}'
)


def load_model(adapter: str | None):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


@torch.no_grad()
def generate(model, tokenizer, messages, max_new_tokens=512):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                         do_sample=False, temperature=None, top_p=None,
                         pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:],
                            skip_special_tokens=True).strip()


def judge(client, prompt, resp_a, resp_b):
    user = (f"TASK PROMPT:\n{prompt}\n\nRESPONSE A:\n{resp_a}\n\n"
            f"RESPONSE B:\n{resp_b}\n\nGrade now.")
    msg = client.messages.create(
        model="claude-sonnet-4-6", max_tokens=300, system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user}])
    text = msg.content[0].text.strip().removeprefix("```json").removesuffix("```").strip()
    return json.loads(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    import anthropic
    client = anthropic.Anthropic()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    rows = [json.loads(l) for l in Path(args.test).read_text().splitlines()]
    rows = random.sample(rows, min(args.n, len(rows)))

    print("Generating with BASE model...")
    base = load_model(None)
    base_outs = [generate(base, tokenizer, r["messages"][:-1]) for r in rows]
    del base
    torch.cuda.empty_cache()

    print("Generating with FINE-TUNED model...")
    ft = load_model(args.adapter)
    ft_outs = [generate(ft, tokenizer, r["messages"][:-1]) for r in rows]
    del ft
    torch.cuda.empty_cache()

    results, wins = [], {"base": 0, "ft": 0, "tie": 0}
    scores = {"base": [], "ft": []}
    for r, b_out, f_out in zip(rows, base_outs, ft_outs):
        prompt = r["messages"][1]["content"]
        flip = random.random() < 0.5 
        a, b = (f_out, b_out) if flip else (b_out, f_out)
        verdict = judge(client, prompt, a, b)
        sa, sb = verdict["score_a"], verdict["score_b"]
        ft_score, base_score = (sa, sb) if flip else (sb, sa)
        scores["ft"].append(ft_score)
        scores["base"].append(base_score)
        w = verdict["winner"]
        if w == "tie":
            wins["tie"] += 1
        elif (w == "A") == flip:
            wins["ft"] += 1
        else:
            wins["base"] += 1
        results.append({"task": r["task"], "prompt": prompt,
                        "base": b_out, "ft": f_out, "verdict": verdict,
                        "ft_score": ft_score, "base_score": base_score})

    summary = {
        "n": len(results),
        "win_rate_ft": wins["ft"] / len(results),
        "win_rate_base": wins["base"] / len(results),
        "tie_rate": wins["tie"] / len(results),
        "mean_score_ft": sum(scores["ft"]) / len(results),
        "mean_score_base": sum(scores["base"]) / len(results),
    }
    Path(args.out).write_text(json.dumps(
        {"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
