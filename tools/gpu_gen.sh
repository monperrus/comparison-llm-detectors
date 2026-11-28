#!/bin/bash
# Run gpu_generate.py for each open-weight generator in turn, on gpu1 (detached by the caller);
# a failing model is reported as "FAILED <model>" and the loop goes on.
# Usage: gpu_gen.sh JOBS OUT [LIMIT]
set -uo pipefail
jobs=$1; out=$2; limit=${3:-}
cd ~/detbench
for m in RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic Qwen/Qwen3.6-27B google/gemma-3-27b-it openai/gpt-oss-20b; do
  echo "== $m $(date -Is)"
  mem=0.9; [[ $m == *70B* ]] && mem=0.97   # 70B FP8 weights leave no KV cache at 0.9 of 80 GB
  HF_HUB_OFFLINE=1 ~/detbench/venv/bin/python gpu_generate.py --model "$m" --jobs "$jobs" --out "$out" \
    --gpu-memory-utilization "$mem" ${limit:+--limit "$limit"} \
    || echo "FAILED $m"   # one model failing must not stop the others
done
echo "DONE $(date -Is)"
