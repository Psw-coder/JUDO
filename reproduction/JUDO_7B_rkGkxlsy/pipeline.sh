#!/usr/bin/env bash
set -Eeo pipefail
cd "$(dirname "$0")"
root="$PWD"
export JUDO_TRAIN_GPUS="${JUDO_TRAIN_GPUS:-2,3}"
export JUDO_EVAL_GPUS="$JUDO_TRAIN_GPUS"
official=/data/disk1/projects/pzh/JUDO/weights
base=/data/disk1/projects/pzh/JUDO/models/Qwen2.5-VL-7B-Instruct
mark() {
    printf '%s\n' "$1" > "$root/.progress.tmp"
    mv "$root/.progress.tmp" "$root/progress"
    printf '[%s] %s\n' "$(date -Is)" "$1"
}
current=waiting_for_pilot
trap 'mark "failed:$current"' ERR
exec > >(tee -a "$root/logs/pipeline.log") 2>&1
mark "$current"
while screen -ls | grep -q '[.]judo7b_mmad_pilot[[:space:]]'; do sleep 8; done
test -s metrics/official/pilot.summary.json

run_train() {
    local phase="$1" stage="$2"
    current="${phase}_${stage}"
    if [[ -f "metrics/done.$current" ]]; then
        return
    fi
    mark "$current"
    bash train_one.sh "$phase" "$stage" 2>&1 | tee -a "logs/train.$phase.$stage.log"
    touch "metrics/done.$current"
}
run_eval() {
    local label="$1" model="$2"
    current="${label}_full_eval"
    if [[ -f "metrics/done.$current" ]]; then
        return
    fi
    mark "$current"
    bash evaluate.sh "$label" "$model" full
    touch "metrics/done.$current"
}
for stage in seg domain grpo; do run_train probe "$stage"; done
run_train full seg
run_eval official "$official"
run_train full domain
run_train full grpo
run_eval reproduced "$root/checkpoints/full/03_GRPO"
run_eval base7b "$base"
mark complete

