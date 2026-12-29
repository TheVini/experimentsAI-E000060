#!/usr/bin/env bash
# From a clean clone, inside WSL2 Ubuntu. Prerequisites: uv, an NVIDIA GPU, the models Qwen/Qwen2.5-7B-Instruct-AWQ and microsoft/Phi-4-mini-instruct in ../../.models (huggingface-cli download, no token), and a C compiler for Triton:
# either `sudo apt install build-essential`, or nothing (without gcc/cc this script falls back to the versioned tools/zigcc shim, no sudo).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ -z "${CC:-}" ] && ! command -v gcc >/dev/null 2>&1 && ! command -v cc >/dev/null 2>&1; then
  export CC="$(cd ../.. && pwd)/tools/zigcc"
fi
export HF_HOME="${HF_HOME:-../../.models}"
# results/docs.json and results/questions.json are stored; to rebuild them: python -m src.genq --stage docs; python -m src.genq --stage questions
uv run --frozen python -m src.main --stage final --model qwen
uv run --frozen python -m src.main --stage final --model phi
uv run --frozen python scripts/analyze.py
# Optional: the lab repository sums the run times with tools/sum_runtime.py; here the runs are in logs/runs.jsonl.
if [ -f ../../tools/sum_runtime.py ]; then python3 ../../tools/sum_runtime.py "$(basename "$PWD")"; fi