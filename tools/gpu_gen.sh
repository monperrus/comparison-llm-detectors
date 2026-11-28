#!/bin/bash
# Run gpu_generate.py for each open-weight generator in turn, on gpu1 (detached by the caller);
# a failing model is reported as "FAILED <model>" and the loop goes on.
# Usage: gpu_gen.sh JOBS OUT [LIMIT]
set -uo pipefail
jobs=$1; out=$2; limit=${3:-}
cd ~/detbench
for m in RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic Qwen/Qwen3.6-27B google/gemma-3-27b-it openai/gpt-oss-20b; do
  echo "== $m $(date -Is)"
  HF_HUB_OFFLINE=1 ~/detbench/venv/bin/python gpu_generate.py --model "$m" --jobs "$jobs" --out "$out" ${limit:+--limit "$limit"} \
    || echo "FAILED $m"   # one model failing must not stop the others
done
echo "DONE $(date -Is)"
