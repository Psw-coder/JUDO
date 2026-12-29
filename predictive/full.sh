#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source predictive/full_env.sh
arms=(sft predict pair exchange)
if [[ $# == 0 ]]; then
    for gpu in 0 1 2 3; do
        test -s "predictive_runs/full_cache/done$gpu"
        test ! -e "predictive_runs/full_${arms[gpu]}"
        read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ",")
        ((free >= 80000 && util < 20)) || { echo "GPU $gpu busy"; exit 1; }
    done
    for gpu in 0 1 2 3; do
        tmux new-session -d -s "judo_full_${arms[gpu]}" bash predictive/full.sh "$gpu"
    done
    exit
fi
export CUDA_VISIBLE_DEVICES=$1
arm=${arms[$1]}
shift
exec >> "predictive_runs/full_$arm.log" 2>&1
python -u -m predictive.full_train "$arm" "$@"
python -u -m predictive.p2_eval "full_$arm"
