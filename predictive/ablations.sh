#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source predictive/full_env.sh
arms=(unused sft_pair spatial weak_pair)
if (( $# )); then
    export CUDA_VISIBLE_DEVICES=$1
    arm=${arms[$1]}
    shift
    exec >>"predictive_runs/full_$arm.log" 2>&1
    python -u -m predictive.full_train "$arm" "$@"
    python -u -m predictive.p2_eval "full_$arm"
    exit
fi
for gpu in 1 2 3; do
    test ! -e "predictive_runs/full_${arms[gpu]}"
    read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    ((free >= 92000 && util < 20)) || { echo "GPU $gpu busy"; exit 1; }
done
for gpu in 1 2 3; do
    tmux new-session -d -s "judo_full_${arms[gpu]}" bash predictive/ablations.sh "$gpu"
done
