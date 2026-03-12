#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

python train.py \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --output_dir outputs/qwen2.5-1.5b-oft-imdb \
  --train_size 8000 \
  --eval_size 1000 \
  --max_length 384 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-5 \
  --weight_decay 0.01 \
  --warmup_ratio 0.03 \
  --logging_steps 10 \
  --save_steps 200 \
  --target_modules q_proj k_proj v_proj o_proj \
  --r 8 \
  --bf16 \
  --eval_before_after
