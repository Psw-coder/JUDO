#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
modes=(calibration no_pair mixed exchange)
variants=(C E F F)
if [[ $# == 0 ]]; then
    test -s predictive_runs/data/p2_pairs.json
    for gpu in 0 1 2 3; do
        test ! -e "predictive_runs/p2_${modes[gpu]}.pipeline.log"
        read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ",")
        ((free >= 49152 && util < 20)) || { echo "GPU $gpu busy"; exit 1; }
    done
    for gpu in 0 1 2 3; do
        tmux new-session -d -s "judo_p2_${modes[gpu]}" bash predictive/p2.sh "$gpu"
    done
    exit
fi
gpu=$1
mode=${modes[gpu]}
name=p2_$mode
exec > "predictive_runs/$name.pipeline.log" 2>&1
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python_bin=${JUDO_PYTHON:-/data/disk1/projects/miniconda3/envs/judo/bin/python}
export CUDA_HOME="$(dirname "$(dirname "$python_bin")")"
export PATH="$CUDA_HOME/bin:$PATH"
if [[ $gpu == 0 ]]; then
    for baseline in stage1_C stage1_F p1_hard p1_real_pair stage1_E; do
        "$python_bin" -u -m predictive.p2_eval "$baseline"
    done
else
    bash predictive/launch.sh "$gpu" "${variants[gpu]}" "$name" --ablation "$mode"
    "$python_bin" -u -m predictive.p2_eval "$name"
fi
