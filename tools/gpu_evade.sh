#!/bin/bash
# Evasion loop on gpu1 (prereg/2026-11-28-prompt-evasion.md): round 0 = starting texts, then up to
# 10 rewrite rounds, each followed by desklib scoring. Resumable: rerun to continue.
# Usage (detached): setsid nohup tools/gpu_evade.sh JOBS DIR [ROUNDS] > evade.log 2>&1 < /dev/null &
set -euo pipefail
jobs=$1; dir=$2; rounds=${3:-10}
cd ~/detbench
py=(env HF_HUB_OFFLINE=1 ~/detbench/venv/bin/python gpu_evade.py)
for r in $(seq 0 "$rounds"); do
  echo "== round $r $(date -Is)"
  "${py[@]}" gen --jobs "$jobs" --dir "$dir" --round "$r"
  "${py[@]}" score --jobs "$jobs" --dir "$dir"
done
echo "DONE $(date -Is)"
