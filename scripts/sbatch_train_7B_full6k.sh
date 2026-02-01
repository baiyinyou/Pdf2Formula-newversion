#!/bin/bash
#SBATCH -A lu2025-7-98
#SBATCH -p gpua40
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -J train_7B_full6k
#SBATCH -o log/train_7B_full6k_%j.log
#SBATCH -e log/train_7B_full6k_%j.err

# 完整 6k 数据集微调 7B
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
[ -f scripts/env_cosmos.sh ] && source scripts/env_cosmos.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 先构建完整训练集（若 1.5B 任务已跑过则直接复用）
echo "[1/2] Building full 6k train_dataset..."
python tools/data/build_train_dataset.py --full

# 训练
echo "[2/2] Training 7B with full 6k..."
python scripts/train_repair_lora.py \
  --model_name Qwen/Qwen2.5-Math-7B-Instruct \
  --full \
  --output_dir models/repair_lora_7B_full6k \
  --num_train_epochs 2
