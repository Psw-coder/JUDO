#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source predictive/full_env.sh
dest=predictive_runs/mmad_ablations
exec >>predictive_runs/mmad_ablations.log 2>&1
python -m predictive.mmad prepare --ablations
for arm in sft_pair spatial weak_pair; do
    echo "Waiting for full_$arm"
    while tmux has-session -t "=judo_full_$arm" 2>/dev/null; do sleep 15; done
    test -s "predictive_runs/full_$arm/step_1664/adapter_model.safetensors"
    tail -n 1 "predictive_runs/full_$arm/metrics.jsonl" | grep '"event": "done"'
done
cmp predictive_runs/mmad/manifest.json "$dest/manifest.json"
pids=()
for gpu in 0 1 2 3; do
    while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 62000 )); do sleep 20; done
    CUDA_VISIBLE_DEVICES=$gpu python -u -m predictive.mmad worker --ablations --rank "$gpu" > "$dest/gpu$gpu.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
python -m predictive.mmad status --ablations
test -s "$dest/summary.json"
exit "$status"
