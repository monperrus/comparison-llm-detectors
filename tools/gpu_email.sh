#!/bin/bash
# Fine-tune and score desklib on emails, on the training host (prereg/2026-12-22-email-finetune.md). The mails are private: every
# file stays in this script's directory (mode 700), to be deleted at the end of the experiment. Put next to it
# gpu_defend.py, gpu_score.py, train.jsonl, texts.jsonl (and check.jsonl for the check). Run detached:
#   gpu_email.sh check          0 epochs, then the released and the saved model on check.jsonl
#   gpu_email.sh bench          60 steps on check.jsonl: speed and memory
#   gpu_email.sh run SEED...    released desklib on texts.jsonl, then per seed: train, score, keep the model
# PY: the Python to use (default ~/detbench/venv/bin/python). TRAIN_ARGS: more gpu_defend.py options, for example
# "--amp fp16 --micro 4 --checkpointing" on an 11 GB card.
# Writes STEP.status: the exit code, at the end, whatever happens.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
step=$1
shift
trap 'echo $? > "$step.status"' EXIT
py=${PY:-$HOME/detbench/venv/bin/python}
read -ra extra <<< "${TRAIN_ARGS:-}"
score() {  # texts out group model
  DEFENDED_MODEL="$PWD/${4:-none}" "$py" gpu_score.py --texts "$1" --out "$2" --groups "$3"
}
if [ "$step" = check ]; then
  "$py" gpu_defend.py --train check.jsonl --out model-0 --epochs 0
  score check.jsonl check-released.jsonl desklib
  score check.jsonl check-saved.jsonl desklib-defended model-0
  exit 0
fi
if [ "$step" = bench ]; then
  "$py" gpu_defend.py --train check.jsonl --out model-bench --epochs 1 --epoch-texts 960 "${extra[@]}"
  exit 0
fi
score texts.jsonl scores-released.jsonl desklib
for seed in "$@"; do
  "$py" gpu_defend.py --train train.jsonl --out "model-$seed" --seed "$seed" "${extra[@]}"
  score texts.jsonl "scores-$seed.jsonl" desklib-defended "model-$seed"
done
