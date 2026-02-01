#!/bin/bash
#SBATCH -A lu2025-7-98
#SBATCH -p gpua40
#SBATCH --gres=gpu:1
#SBATCH -t 08:00:00
#SBATCH -J train_1.5B_full6k
#SBATCH -o log/train_1.5B_full6k_%j.log
#SBATCH -e log/train_1.5B_full6k_%j.err

# 完整 6k 数据集（with_gt + short_noise + long_noise 不调节比例）微调 1.5B
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
[ -f scripts/env_cosmos.sh ] && source scripts/env_cosmos.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 先构建完整训练集
echo "[1/2] Building full 6k train_dataset..."
python tools/data/build_train_dataset.py --full

# 训练
echo "[2/2] Training 1.5B with full 6k..."
python scripts/train_repair_lora.py \
  --full \
  --output_dir models/repair_lora_1.5B_full6k \
  --num_train_epochs 2
