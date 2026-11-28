#!/bin/bash
# One-time setup on gpu1: pinned official detector code + model weights.
# Run detached: setsid nohup ./gpu_setup.sh > setup.log 2>&1 < /dev/null &
set -euo pipefail
cd ~/detbench
mkdir -p ext
clone() {  # repo commit dir
  [ -d "ext/$3" ] || git clone -q "https://github.com/$1" "ext/$3"
  git -C "ext/$3" checkout -q "$2"
}
clone ahans30/Binoculars c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8 Binoculars
clone baoguangsheng/fast-detect-gpt 971b05202bac2bb504d60c0ac0812fea7a8f7c82 fast-detect-gpt
clone superannotateai/generated_text_detector dbd6317968d144291192a2baf33e11df4e6cdf65 generated_text_detector
~/detbench/venv/bin/pip install -q scipy sentencepiece protobuf
for m in tiiuae/falcon-7b tiiuae/falcon-7b-instruct desklib/ai-text-detector-v1.01 SuperAnnotate/ai-detector \
         TrustSafeAI/RADAR-Vicuna-7B openai-community/roberta-large-openai-detector \
         RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic; do
  echo "== $m $(date -Is)"
  ~/detbench/venv/bin/python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.py','tokenizer*']))" "$m"
done
echo "SETUP DONE $(date -Is)"
