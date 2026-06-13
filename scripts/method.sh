#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh [dataset]
#
# Environment:
#   EAGLE_STAGES=structure,time,hybrid  Comma-separated official stages to run.
#   EAGLE_HYBRID_YITA=<float>          Optional previously validated yita for
#                                      resuming the hybrid test stage.
#   EAGLE_SKIP_EVAL=1                  Skip final scoring for partial recovery
#                                      jobs that do not produce hybrid outputs.

set -euo pipefail

cd /home/user

DATASET="${1:-wikipedia}"
EPOCHS="${EAGLE_MAX_EPOCHS:-100}"
GPU_ID="${EAGLE_GPU_ID:-0}"
STAGES=",${EAGLE_STAGES:-structure,time,hybrid},"
PARAM_FILE="method/EAGLE_upstream/link_prediction/hybrid_best_param/${DATASET}.json"

mkdir -p outputs/eagle/"${DATASET}"
mkdir -p method/EAGLE_upstream/data

if [ ! -s "data/downloads/${DATASET}/ml_${DATASET}.csv" ]; then
  bash scripts/download.sh
fi

if [ ! -s "data/downloads/${DATASET}/ml_${DATASET}.csv" ]; then
  echo "Missing data/downloads/${DATASET}/ml_${DATASET}.csv after running scripts/download.sh" >&2
  exit 1
fi

if [ ! -f "${PARAM_FILE}" ]; then
  echo "Missing ${PARAM_FILE}; this wrapper supports datasets configured by the official EAGLE release." >&2
  exit 1
fi

read -r STRUCT_TOPK STRUCT_ALPHA STRUCT_BETA TIME_TOPK TIME_FLAG TIME_LR TIME_WD TIME_BS < <(
  python - "${PARAM_FILE}" <<'PY'
import json
import sys

with open(sys.argv[1], "r") as handle:
    params = json.load(handle)

print(
    params["structure"]["topk"],
    params["structure"]["alpha"],
    params["structure"]["beta"],
    params["time"]["topk"],
    params["time"]["topk_sample_flag"],
    params["time"]["lr"],
    params["time"]["wd"],
    params["time"]["bs"],
)
PY
)

rm -rf "method/EAGLE_upstream/data/${DATASET}"
ln -s "/home/user/data/downloads/${DATASET}" "method/EAGLE_upstream/data/${DATASET}"

cd /home/user/method/EAGLE_upstream/link_prediction

if [[ "${STAGES}" == *",structure,"* ]]; then
  python train_structure.py \
    --dataset_name "${DATASET}" \
    --topk "${STRUCT_TOPK}" \
    --alpha "${STRUCT_ALPHA}" \
    --beta "${STRUCT_BETA}" \
    --sim mul_wo_norm \
    --gpu "${GPU_ID}" \
    2>&1 | tee "/home/user/outputs/eagle/${DATASET}/structure.log"
fi

if [[ "${STAGES}" == *",time,"* ]]; then
  python train_time.py \
    --dataset_name "${DATASET}" \
    --topk "${TIME_TOPK}" \
    --topk_sample_flag "${TIME_FLAG}" \
    --lr "${TIME_LR}" \
    --weight_decay "${TIME_WD}" \
    --batch_size "${TIME_BS}" \
    --num_epochs "${EPOCHS}" \
    --gpu "${GPU_ID}" \
    2>&1 | tee "/home/user/outputs/eagle/${DATASET}/time.log"
fi

if [[ "${STAGES}" == *",hybrid,"* ]]; then
  HYBRID_ARGS=(--dataset_name "${DATASET}" --gpu "${GPU_ID}")
  if [ -n "${EAGLE_HYBRID_YITA:-}" ]; then
    HYBRID_ARGS+=(--yita "${EAGLE_HYBRID_YITA}")
  fi
  python train_hybrid.py "${HYBRID_ARGS[@]}" \
    2>&1 | tee "/home/user/outputs/eagle/${DATASET}/hybrid.log"
fi

cd /home/user
if [ "${EAGLE_SKIP_EVAL:-0}" != "1" ]; then
  bash scripts/evaluate.sh "${DATASET}" "outputs/eagle/${DATASET}" "EAGLE_Hybrid"
fi
