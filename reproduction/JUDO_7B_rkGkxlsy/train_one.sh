#!/usr/bin/env bash
set -Eeo pipefail
cd "$(dirname "$0")"
phase="$1"; stage="$2"
root="$PWD"
source /data/disk1/projects/miniconda3/etc/profile.d/conda.sh
conda activate judo
if [[ -s "$root/data/authorized_gpus" ]]; then
    JUDO_TRAIN_GPUS="$(cat "$root/data/authorized_gpus")"
fi
export CUDA_VISIBLE_DEVICES="${JUDO_TRAIN_GPUS:-2,3}" HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_DEBUG=WARN
export LD_PRELOAD=/data/disk1/projects/pzh/JUDO/smoke_runs/three_stage_vQJmYtGR/nccl_cu12_2_27_7/libnccl.so.2
export CUDA_HOME="$CONDA_PREFIX" TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
project="$root/code/open-r1-multimodal"
export PYTHONPATH="$project/src"
ds_cfg="$project/local_scripts/zero3.json"
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
world="${#cards[@]}"
printf 'Active GPUs: %s (world size %s)
' "$CUDA_VISIBLE_DEVICES" "$world"
if [[ "$world" == 4 && ! -e "$root/metrics/four_gpu_nccl.ok" ]]; then
    nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits |
        awk '$1<78000{busy=1} END{exit busy}'
    timeout -k 8s 90s torchrun --standalone --nproc_per_node=4 "$root/four_gpu_nccl.py" | tee "$root/logs/four_gpu_nccl.log"
    touch "$root/metrics/four_gpu_nccl.ok"
fi
(( 4 % world == 0 ))
sft_accum=$((4/world))
grpo_micro="${JUDO_GRPO_MICRO:-2}"
(( 8 % (world * grpo_micro) == 0 ))
grpo_accum=$((8/(world*grpo_micro)))
ckpts="$root/checkpoints/$phase"
mmad=/data/disk1/projects/datasets/MMAD
base=/data/disk1/projects/pzh/JUDO/models/Qwen2.5-VL-7B-Instruct
mkdir -p "$ckpts"

common=(--deepspeed "$ds_cfg" --gradient_checkpointing true --bf16 true --report_to none --seed 42 --dataloader_num_workers 0 --save_safetensors true)
probe=()
if [[ "$phase" == probe ]]; then
    probe=(--max_steps 1)
fi
case "$stage" in
  seg)
    entry=seg_sft.py
    flags=(--model_name_or_path "$base" --dataset_name "$root/data/seg.yaml" --output_dir "$ckpts/01_seg_SFT"
           --grid_size 16 --coverage_thresh 0.02 --learning_rate 1e-6 --num_train_epochs 8 --max_seq_length 2048
           --per_device_train_batch_size 1 --gradient_accumulation_steps "$sft_accum" --logging_steps 20
           --save_strategy epoch --save_total_limit 2)
    ;;
  domain)
    entry=sft.py
    flags=(--model_name_or_path "$ckpts/01_seg_SFT" --dataset_name "$root/data/domain.yaml" --image_root "$mmad" --output_dir "$ckpts/02_domain_SFT"
           --learning_rate 5e-7 --num_train_epochs 2 --packing true --max_seq_length 4096
           --per_device_train_batch_size 1 --gradient_accumulation_steps "$sft_accum" --logging_steps 1
           --save_strategy epoch --save_total_limit 2)
    ;;
  grpo)
    entry=grpo_seg_twoimg.py
    flags=(--model_name_or_path "$ckpts/02_domain_SFT" --dataset_name "$root/data/grpo.yaml" --image_root "$mmad" --output_dir "$ckpts/03_GRPO"
           --max_prompt_length 1024 --max_completion_length 256 --num_generations 16
           --per_device_train_batch_size "$grpo_micro" --gradient_accumulation_steps "$grpo_accum" --logging_steps 1
           --torch_dtype bfloat16 --data_seed 42 --attn_implementation flash_attention_2 --num_train_epochs 14
           --save_strategy steps --save_steps 500 --save_total_limit 4)
    ;;
  *)
    exit 2
    ;;
esac
if [[ "$phase" == probe ]]; then
    probe+=(--logging_steps 1 --save_strategy no)
fi
command=(torchrun --standalone "--nproc_per_node=$world" "$project/src/open_r1/$entry" "${common[@]}" "${flags[@]}" "${probe[@]}")
printf '%q ' "${command[@]}"
printf '\n'
"${command[@]}"

case "$stage" in
    seg) checkpoint="$ckpts/01_seg_SFT" ;;
    domain) checkpoint="$ckpts/02_domain_SFT" ;;
    grpo) checkpoint="$ckpts/03_GRPO" ;;
esac
python "$root/verify_stage.py" "$checkpoint"
