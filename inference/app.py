import argparse

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

QGEN_SYSTEM = (
    "You are an expert AI/ML interviewer. Given a job context, produce exactly 3 "
    "interview questions tailored to it. Number them 1-3. For each question add a "
    "one-line note in parentheses saying what a strong answer must cover. "
    "Output only the questions, no preamble."
)
EVAL_SYSTEM = (
    "You are an expert AI/ML interview coach. Given an interview question and a "
    "candidate's answer, respond with:\n"
    "Score: X/10\nStrengths: <1-2 bullets>\nGaps: <1-2 bullets>\n"
    "Model answer: <3-5 sentence ideal answer>\n"
    "Be specific and technical. No preamble."
)


def build_pipeline(adapter):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    @torch.no_grad()
    def chat(system, user, max_new_tokens=600):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=True, temperature=0.7, top_p=0.9,
                             pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0][inputs.input_ids.shape[1]:],
                                skip_special_tokens=True).strip()

    return chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args()
    chat = build_pipeline(args.adapter)

    def gen_questions(role, focus, difficulty):
        user = (f"Role: {role}.\nFocus area: {focus}. "
                f"Difficulty: {difficulty}.\nGenerate the interview questions.")
        return chat(QGEN_SYSTEM, user)

    def grade(question, answer):
        user = f"Question: {question}\nCandidate answer: {answer}\n\nGrade this answer."
        return chat(EVAL_SYSTEM, user)

    with gr.Blocks(title="InterviewForge") as demo:
        gr.Markdown("# InterviewForge\nQLoRA fine-tuned Llama 3.2 3B — AI/ML interview coach")
        with gr.Tab("Generate Questions"):
            role = gr.Textbox(label="Role / JD context",
                              value="Entry Level ML Engineer at an AI startup")
            focus = gr.Textbox(label="Focus area", value="LLM fine-tuning (LoRA/QLoRA)")
            diff = gr.Radio(["easy", "medium", "hard"], value="medium", label="Difficulty")
            out1 = gr.Textbox(label="Questions", lines=10)
            gr.Button("Generate").click(gen_questions, [role, focus, diff], out1)
        with gr.Tab("Grade My Answer"):
            q = gr.Textbox(label="Interview question", lines=3)
            a = gr.Textbox(label="Your answer", lines=6)
            out2 = gr.Textbox(label="Feedback", lines=12)
            gr.Button("Grade").click(grade, [q, a], out2)

    demo.launch(share=True)


if __name__ == "__main__":
    main()
