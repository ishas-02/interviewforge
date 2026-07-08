"""
Synthetic dataset generation via knowledge distillation from a teacher LLM.

Generates two task types for the InterviewForge student model:
  1. QGEN : job description + focus area -> tailored interview questions
  2. EVAL : interview question + candidate answer -> rubric-based feedback

Usage:
    export ANTHROPIC_API_KEY=...          # or OPENAI_API_KEY with --provider openai
    python data/generate_dataset.py --n-qgen 800 --n-eval 800 --out data/raw_dataset.jsonl
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

ROLES = [
    "Machine Learning Engineer", "AI Engineer", "Applied Scientist",
    "Data Scientist", "MLOps Engineer", "Software Engineer, ML Platform",
    "NLP Engineer", "Research Engineer", "Computer Vision Engineer",
    "GenAI Engineer", "LLM Engineer",
]

SENIORITY = ["New Grad", "Entry Level", "Mid Level"]

FOCUS_AREAS = [
    "transformer architecture", "attention mechanisms", "LLM fine-tuning (LoRA/QLoRA)",
    "RLHF and preference optimization", "quantization and model compression",
    "RAG and vector databases", "prompt engineering", "LLM evaluation",
    "classical ML fundamentals", "deep learning fundamentals",
    "ML system design", "data pipelines and feature engineering",
    "tool calling and agents", "inference optimization and serving",
    "probability and statistics", "Python and coding for ML",
]

COMPANY_TYPES = [
    "an early-stage AI startup", "a FAANG-scale tech company",
    "a fintech company adopting LLMs", "a healthcare AI company",
    "an enterprise SaaS company", "a consulting firm building GenAI solutions",
]

DIFFICULTY = ["easy", "medium", "hard"]

ANSWER_QUALITY = [
    "a strong, mostly correct answer with minor gaps",
    "a partially correct answer that confuses two related concepts",
    "a vague answer that uses buzzwords without depth",
    "a wrong answer built on a common misconception",
    "an excellent, complete answer",
]

QGEN_SYSTEM = (
    "You are an expert AI/ML interviewer. Given a job context, produce exactly 3 "
    "interview questions tailored to it. Number them 1-3. For each question add a "
    "one-line note in parentheses saying what a strong answer must cover. "
    "Output only the questions, no preamble."
)

EVAL_SYSTEM = (
    "You are an expert AI/ML interview coach. Given an interview question and a "
    "candidate's answer, respond with:\n"
    "Score: X/10\n"
    "Strengths: <1-2 bullets>\n"
    "Gaps: <1-2 bullets>\n"
    "Model answer: <3-5 sentence ideal answer>\n"
    "Be specific and technical. No preamble."
)


def build_qgen_prompt() -> str:
    role = random.choice(ROLES)
    level = random.choice(SENIORITY)
    focus = random.choice(FOCUS_AREAS)
    company = random.choice(COMPANY_TYPES)
    diff = random.choice(DIFFICULTY)
    return (
        f"Role: {level} {role} at {company}.\n"
        f"Focus area: {focus}. Difficulty: {diff}.\n"
        f"Generate the interview questions."
    )


def build_eval_prompt(client, provider: str, model: str) -> str:
    focus = random.choice(FOCUS_AREAS)
    quality = random.choice(ANSWER_QUALITY)
    seed_prompt = (
        f"Write one {random.choice(DIFFICULTY)} AI/ML interview question about {focus}, "
        f"then write {quality} as if a candidate said it out loud (3-6 sentences). "
        f"Format exactly as:\nQuestion: ...\nCandidate answer: ..."
    )
    pair = call_teacher(client, provider, model, "You write realistic interview transcripts.", seed_prompt)
    return pair + "\n\nGrade this answer."


def call_teacher(client, provider: str, model: str, system: str, user: str) -> str:
    for attempt in range(4):
        try:
            if provider == "anthropic":
                resp = client.messages.create(
                    model=model, max_tokens=700, system=system,
                    messages=[{"role": "user", "content": user}],
                )
                return resp.content[0].text.strip()
            else: 
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    max_tokens=700,
                )
                return resp.choices[0].message.content.strip()
        except Exception as e:  
            wait = 2 ** attempt
            print(f"  retry in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError("Teacher API failed after retries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None, help="teacher model id")
    ap.add_argument("--n-qgen", type=int, default=800)
    ap.add_argument("--n-eval", type=int, default=800)
    ap.add_argument("--out", default="data/raw_dataset.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    if args.provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        model = args.model or "claude-sonnet-4-6"
    else:
        import openai
        client = openai.OpenAI()
        model = args.model or "gpt-4o"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as f:
        for i in range(args.n_qgen):
            user = build_qgen_prompt()
            answer = call_teacher(client, args.provider, model, QGEN_SYSTEM, user)
            f.write(json.dumps({"task": "qgen", "system": QGEN_SYSTEM,
                                "user": user, "assistant": answer}) + "\n")
            if i % 25 == 0:
                print(f"qgen {i}/{args.n_qgen}")

        for i in range(args.n_eval):
            user = build_eval_prompt(client, args.provider, model)
            answer = call_teacher(client, args.provider, model, EVAL_SYSTEM, user)
            f.write(json.dumps({"task": "eval", "system": EVAL_SYSTEM,
                                "user": user, "assistant": answer}) + "\n")
            if i % 25 == 0:
                print(f"eval {i}/{args.n_eval}")

    print(f"Done -> {out_path}")


if __name__ == "__main__":
    main()
