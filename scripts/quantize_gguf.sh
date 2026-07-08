#!/usr/bin/env bash
# Convert the merged model to GGUF and quantize to 4-bit (Q4_K_M) with llama.cpp.
#
# Usage: bash scripts/quantize_gguf.sh outputs/interviewforge-3b-merged

set -euo pipefail
MERGED_DIR=${1:-outputs/interviewforge-3b-merged}

if [ ! -d "llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp
  pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
  cmake -S llama.cpp -B llama.cpp/build
  cmake --build llama.cpp/build --target llama-quantize llama-cli -j
fi

# 1) HF -> GGUF (fp16)
python llama.cpp/convert_hf_to_gguf.py "$MERGED_DIR" \
  --outfile interviewforge-3b-f16.gguf --outtype f16

# 2) fp16 GGUF -> 4-bit Q4_K_M
./llama.cpp/build/bin/llama-quantize \
  interviewforge-3b-f16.gguf interviewforge-3b-Q4_K_M.gguf Q4_K_M

ls -lh interviewforge-3b-*.gguf

echo "Try it on CPU:"
echo './llama.cpp/build/bin/llama-cli -m interviewforge-3b-Q4_K_M.gguf -cnv \
  -p "You are an expert AI/ML interviewer."'
