#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source predictive/full_env.sh
lane=$1
gpu=$((2*lane))
exec >>"predictive_runs/mmad_ablations/early$gpu.log" 2>&1
echo "Waiting for R4 final checkpoint on GPU $gpu"
while true; do
    if [[ -e predictive_runs/mmad_ablations/R3_0.jsonl || -e predictive_runs/full_eval/full_weak_pair.json ]]; then exit 0; fi
    if [[ -s predictive_runs/full_spatial/step_1664/normality.pt ]] &&
       (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) >= 62000 )); then
        if ((lane==0)) || ! tmux has-session -t '=judo_full_spatial' 2>/dev/null; then break; fi
    fi
    sleep 15
done
CUDA_VISIBLE_DEVICES=$gpu python -u -m predictive.mmad_early "$lane"
