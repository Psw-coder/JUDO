#!/usr/bin/env bash
set -Eeo pipefail
cd "$(dirname "$0")"
source /data/disk1/projects/miniconda3/etc/profile.d/conda.sh
conda activate judo
export CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/open-r1-multimodal/src"
export OMP_NUM_THREADS=4
work=$PWD
src="$work/open-r1-multimodal/src/open_r1"
mmad=/data/disk1/projects/datasets/MMAD
start_at=${1:-seg}
exec > >(tee -a "$work/run.log") 2>&1
trap 'printf "%s\\n" "failed:$current" > "$work/status"' ERR
current=prepare
printf '%s\n' started > "$work/status"
common=(--max_steps 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --learning_rate 1e-6 --bf16 true --gradient_checkpointing true --optim adamw_torch_fused --report_to none --logging_steps 1 --dataloader_num_workers 0 --seed 42)
if [[ "$start_at" == seg ]]; then
    current=seg
    echo seg > "$work/status"
    python "$src/seg_sft.py" --model_name_or_path "$work/00_Qwen2.5-VL-3B-Instruct" --dataset_name "$work/data/seg.yaml" --output_dir "$work/01_seg_SFT" --save_strategy no --torch_dtype float32 --attn_implementation sdpa --grid_size 16 --coverage_thresh 0.02 "${common[@]}" 2>&1 | tee "$work/01_seg.log"
    test -f "$work/01_seg_SFT/config.json"
fi
if [[ "$start_at" != grpo ]]; then
    current=domain
    echo domain > "$work/status"
    python "$src/sft.py" --model_name_or_path "$work/01_seg_SFT" --dataset_name "$work/data/domain.yaml" --image_root "$mmad" --output_dir "$work/02_domain_SFT" --save_strategy no --torch_dtype float32 --attn_implementation sdpa "${common[@]}" 2>&1 | tee "$work/02_domain.log"
    test -f "$work/02_domain_SFT/config.json"
fi
current=grpo
echo grpo > "$work/status"
python "$src/grpo_seg_twoimg.py" --model_name_or_path "$work/02_domain_SFT" --dataset_name "$work/data/grpo.yaml" --image_root "$mmad" --output_dir "$work/03_GRPO" --save_strategy steps --save_steps 1 --save_only_model true --save_total_limit 1 --num_generations 4 --max_completion_length 128 --max_pixels 50176 --torch_dtype bfloat16 --attn_implementation flash_attention_2 "${common[@]}" 2>&1 | tee "$work/03_grpo.log"
test -f "$work/03_GRPO/config.json"
printf '%s\n' completed > "$work/status"
