#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source predictive/full_env.sh
export MPLBACKEND=Agg
dest=predictive_runs/judo_generate
mkdir -p "$dest"
exec >>"$dest/launch.log" 2>&1
date -u
python -u -m predictive.judo_generate check
pids=()
for gpu in 0 1 2 3; do
    if ((gpu<2)); then arm=R2; else arm=R3; fi
    lane=$((gpu%2))
    CUDA_VISIBLE_DEVICES=$gpu python -u -m predictive.judo_generate work --arm "$arm" --lane "$lane" >>"$dest/gpu$gpu.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
python -m predictive.judo_generate report
exit "$status"
