#!/usr/bin/env bash
set -Eeo pipefail
cd "$(dirname "$0")"
source /data/disk1/projects/miniconda3/etc/profile.d/conda.sh
conda activate judo
export CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/open-r1-multimodal/src" OMP_NUM_THREADS=4 DEBUG_MODE=true LOG_PATH="$PWD/grpo_reward_predictions.log"
trap 'printf "failed\n" > "$PWD/reward.status"' ERR
printf 'running\n' > reward.status
python open-r1-multimodal/src/open_r1/grpo_seg_twoimg.py \
  --model_name_or_path "$PWD/02_domain_SFT" --dataset_name "$PWD/data/grpo_reward.yaml" \
  --image_root /data/disk1/projects/datasets/MMAD --output_dir "$PWD/04_GRPO_reward" \
  --save_strategy no --num_generations 4 --max_completion_length 192 --max_pixels 50176 --temperature 0.9 \
  --torch_dtype bfloat16 --attn_implementation flash_attention_2 --max_steps 1 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --learning_rate 1e-6 --bf16 true \
  --gradient_checkpointing true --optim adamw_torch_fused --report_to none --logging_steps 1 \
  --dataloader_num_workers 0 --seed 42 2>&1 | tee "$PWD/04_grpo_reward.log"
test -f "$PWD/04_GRPO_reward/config.json"
printf 'completed\n' > reward.status
