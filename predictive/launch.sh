#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=${1:?GPU index}
variant=${2:?variant C D E F}
name=${3:?unique run name}
shift 3
[[ $gpu =~ ^[0-9]+$ && $variant =~ ^[CDEF]$ && $name =~ ^[a-zA-Z0-9_-]+$ ]]
test -s predictive_runs/data/audit.json
test ! -e "predictive_runs/$name"
test ! -e "predictive_runs/$name.log"
read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ",")
((free >= 49152 && util < 20)) || { echo "GPU $gpu busy ($free MiB free, $util% utilization)"; exit 1; }
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python_bin=${JUDO_PYTHON:-/data/disk1/projects/miniconda3/envs/judo/bin/python}
export CUDA_HOME="$(dirname "$(dirname "$python_bin")")"
export PATH="$CUDA_HOME/bin:$PATH"
exec "$python_bin" -u -m predictive.train --variant "$variant" --run "$name" "$@" > "predictive_runs/$name.log" 2>&1
