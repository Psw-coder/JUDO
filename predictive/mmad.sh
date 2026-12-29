#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source predictive/full_env.sh
python -m predictive.mmad prepare
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu python -u -m predictive.mmad worker --rank "$gpu" > "predictive_runs/mmad/gpu$gpu.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
python -m predictive.mmad status
exit "$status"
