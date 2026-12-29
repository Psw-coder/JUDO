#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source predictive/full_env.sh
if [[ ! -f predictive_runs/full_cache/index.json ]]; then python -m predictive.full_cache; fi
for gpu in 0 1 2 3; do
    if [[ ! -f predictive_runs/full_cache/done$gpu ]]; then
        tmux new-session -d -s "judo_vision_$gpu" "source predictive/full_env.sh; CUDA_VISIBLE_DEVICES=$gpu python -u -m predictive.full_cache --rank $gpu > predictive_runs/full_cache/$gpu.log 2>&1"
    fi
done
