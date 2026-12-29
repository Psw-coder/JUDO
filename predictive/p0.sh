#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME=${JUDO_ENV:-/data/disk1/projects/miniconda3/envs/judo}
export PATH="$CUDA_HOME/bin:$PATH" OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
dest=${1:-predictive_runs/p0}
variants=(C D E F)
for gpu in 0 1 2 3; do
    read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ",")
    ((free >= 32768 && util < 20)) || { echo "GPU $gpu busy"; exit 1; }
done
mkdir "$dest"
pids=()
for gpu in 0 1 2 3; do
    v=${variants[gpu]}
    CUDA_VISIBLE_DEVICES=$gpu python -u -m predictive.p0 "$v" "$dest" > "$dest/$v.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
