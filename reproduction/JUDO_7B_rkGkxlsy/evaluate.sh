#!/usr/bin/env bash
set -Eeo pipefail
cd "$(dirname "$0")"
root="$PWD"
source /data/disk1/projects/miniconda3/etc/profile.d/conda.sh
conda activate judo
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
label="$1"; model="$2"; split="$3"; batch="${4:-16}"
gpus="${JUDO_EVAL_GPUS:-2,3}"
if [[ "$split" == full && -s "$root/data/authorized_gpus" ]]; then
    gpus="$(cat "$root/data/authorized_gpus")"
fi
IFS=, read -ra cards <<< "$gpus"
pids=()
for i in "${!cards[@]}"; do
   CUDA_VISIBLE_DEVICES="${cards[i]}" python eval/run_mmad.py work --model "$model" --label "$label" --split "$split" --rank "$i" --world "${#cards[@]}" --batch "$batch" > "logs/eval.${label}.${split}.rank${i}.log" 2>&1 &
   pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 ))
CUDA_VISIBLE_DEVICES="${cards[0]}" python eval/run_mmad.py score --label "$label" --split "$split" | tee "logs/eval.${label}.${split}.score.log"

for subset in all heldout; do
    python eval/score_7task.py "metrics/$label/$split.$subset.json" > "logs/eval.$label.$split.$subset.seven_tasks.log"
done

if [[ "$split" == full && "$label" == base7b ]]; then
    python compare.py | tee logs/eval.comparison.log
fi
