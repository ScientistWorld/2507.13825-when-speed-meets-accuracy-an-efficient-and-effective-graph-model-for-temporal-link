#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

DATASET="${1:-wikipedia}"
EPOCHS="${EAGLE_MAX_EPOCHS:-100}"
GPU_ID="${EAGLE_GPU_ID:-0}"

mkdir -p outputs/eagle/"${DATASET}"
mkdir -p method/EAGLE_upstream/data

if [ ! -s "data/downloads/${DATASET}/ml_${DATASET}.csv" ]; then
  bash scripts/download.sh
fi

rm -rf "method/EAGLE_upstream/data/${DATASET}"
ln -s "/home/user/data/downloads/${DATASET}" "method/EAGLE_upstream/data/${DATASET}"

cd /home/user/method/EAGLE_upstream/link_prediction

python train_structure.py \
  --dataset_name "${DATASET}" \
  --topk 100 \
  --alpha 0.9 \
  --beta 0.8 \
  --sim mul_wo_norm \
  --gpu "${GPU_ID}" \
  2>&1 | tee "/home/user/outputs/eagle/${DATASET}/structure.log"

python train_time.py \
  --dataset_name "${DATASET}" \
  --topk 15 \
  --topk_sample_flag last \
  --lr 0.001 \
  --weight_decay 5e-5 \
  --batch_size 200 \
  --num_epochs "${EPOCHS}" \
  --gpu "${GPU_ID}" \
  2>&1 | tee "/home/user/outputs/eagle/${DATASET}/time.log"

python train_hybrid.py \
  --dataset_name "${DATASET}" \
  --gpu "${GPU_ID}" \
  2>&1 | tee "/home/user/outputs/eagle/${DATASET}/hybrid.log"

cd /home/user
bash scripts/evaluate.sh "${DATASET}"
