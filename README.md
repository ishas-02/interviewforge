# InterviewForge 🔨

**A QLoRA fine-tuned, quantized 3B LLM that generates role-specific AI/ML interview questions and grades candidate answers — trained on synthetic data distilled from a frontier model, evaluated with an LLM-as-judge, and benchmarked across precisions.**

> Built to demonstrate the full lifecycle of specializing a small open model:
> **synthetic data (distillation) → QLoRA fine-tuning (PEFT) → LLM-as-judge evaluation → GGUF 4-bit quantization → deployment benchmark.**

## Why this project

Frontier models are great at interview coaching, but they're large, expensive, and API-bound.
InterviewForge shows you can distill a *narrow* capability into a 3B model that runs on a
laptop CPU after quantization — and measures exactly what quality/speed/memory you trade away.

## Architecture

```
Teacher LLM (Claude/GPT-4)
      │  synthetic Q&A + grading transcripts (~1.6k examples)
      ▼
prepare_dataset.py ── dedup, length filter, train/val/TEST split
      ▼
Llama 3.2 3B Instruct  ──►  QLoRA (4-bit NF4 base + rank-16 LoRA, all linear layers)
      ▼
merge_adapter.py (fp16 merge)
      ▼
llama.cpp → GGUF → Q4_K_M (4-bit, runs on CPU)
      ▼
Evaluation: LLM-as-judge win-rate  +  latency / tokens-per-sec / VRAM benchmark
```

## Quickstart

```bash
pip install -r requirements.txt
huggingface-cli login    # accept the Llama 3.2 license on HF first

# 1. Generate synthetic training data (distillation from a teacher model)
export ANTHROPIC_API_KEY=...
python data/generate_dataset.py --n-qgen 800 --n-eval 800

# 2. Clean, dedupe, split (held-out test set BEFORE training)
python data/prepare_dataset.py

# 3. QLoRA fine-tune (fits a free Colab T4, ~1-2 hrs)
python training/train_qlora.py

# 4. Evaluate: base vs fine-tuned, judged blind with randomized A/B order
python eval/judge_eval.py --adapter outputs/interviewforge-3b-qlora --n 100

# 5. Systems benchmark: fp16 vs 4-bit (TTFT, tokens/sec, peak VRAM)
python eval/benchmark.py --adapter outputs/interviewforge-3b-qlora

# 6. Merge adapter + quantize to GGUF Q4_K_M for CPU inference
python training/merge_adapter.py --adapter outputs/interviewforge-3b-qlora \
    --out outputs/interviewforge-3b-merged
bash scripts/quantize_gguf.sh outputs/interviewforge-3b-merged

# 7. Demo app
python inference/app.py --adapter outputs/interviewforge-3b-qlora
```

## Results (fill in after your runs)

### Quality — LLM-as-judge on 100 held-out prompts (blind, randomized order)

| Model | Win rate | Mean rubric score (1-10) |
|---|---|---|
| Base Llama 3.2 3B Instruct | __% | __ |
| **+ QLoRA fine-tune** | **__%** | **__** |
| Tie | __% | — |

### Systems — 200-token generation, T4 GPU, mean of 10 runs

| Precision | TTFT (ms) | Tokens/sec | Peak VRAM (GB) | Disk size |
|---|---|---|---|---|
| fp16 | __ | __ | __ | ~6.4 GB |
| 4-bit NF4 (bnb) | __ | __ | __ | ~2.0 GB |
| GGUF Q4_K_M (CPU, llama-bench) | __ | __ | — (RAM: __) | ~2.0 GB |

## Key design decisions (interview talking points)

- **Distillation via synthetic data:** teacher responses become supervised targets;
  prompt diversity (roles × focus areas × difficulty × answer quality) prevents mode collapse.
- **QLoRA details:** NF4 + double quantization for the frozen base, bf16 rank-16 adapters on
  *all* linear projections, paged 8-bit AdamW — trainable params ≈ 0.8% of the model.
- **Honest eval:** test split created before training; judge sees answers blind with
  randomized A/B order to control position bias. Known limitation: judge/teacher
  self-preference bias.
- **Two different 4-bits:** QLoRA's 4-bit is for *training memory*; Q4_K_M GGUF is
  *post-training quantization* for deployment. Decode speed improves because autoregressive
  decoding is memory-bandwidth-bound.

## Limitations & future work

- DPO pass on preference pairs (concise vs. verbose feedback) to sharpen grading style.
- Contamination check between train and test prompts beyond exact-hash dedup.
- Compare Q4_K_M vs Q8_0 vs AWQ/GPTQ quality drop with the same judge harness.
- Serve adapter with vLLM multi-LoRA instead of merging.

## License / attribution

Base model: Meta Llama 3.2 (subject to the Llama Community License). Synthetic data
generated with a teacher LLM; see provider terms regarding training on outputs.
