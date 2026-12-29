#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variants=(D D F F)
modes=(direct no_reg hard real_pair)
controls=(C D E F)
if [[ $# == 0 ]]; then
    test -s predictive_runs/data/p1_pairs.json
    for mode in "${modes[@]}"; do
        test ! -e "predictive_runs/p1_$mode.log"
    done
    for gpu in 0 1 2 3; do
        tmux new-session -d -s "judo_p1_${modes[gpu]}" bash predictive/p1.sh "$gpu"
    done
    exit
fi
gpu=$1
mode=${modes[gpu]}
name=p1_$mode
exec > "predictive_runs/$name.pipeline.log" 2>&1
bash predictive/launch.sh "$gpu" "${variants[gpu]}" "$name" --ablation "$mode"
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python_bin=${JUDO_PYTHON:-/data/disk1/projects/miniconda3/envs/judo/bin/python}
export CUDA_HOME="$(dirname "$(dirname "$python_bin")")"
export PATH="$CUDA_HOME/bin:$PATH"
"$python_bin" -u -m predictive.p1_eval "$name"
"$python_bin" -u -m predictive.p1_eval "stage1_${controls[gpu]}"
