#!/bin/bash
# Train EAGLE on one dataset's pre-test stream and package it as a streaming
# predictor under outputs/<Method>/ (default outputs/EAGLE_Hybrid).
#
# Usage:
#   bash scripts/method.sh <dataset>
#
# Stages (official code in method/EAGLE_upstream/link_prediction, paper
# settings from hybrid_best_param/<dataset>.json):
#   negatives  cached train / validation negatives (1 per positive)
#   structure  EAGLE-Struc.: T-PPR over train + validation, state exported
#   time       EAGLE-Time: up to 100 epochs, early stopping (patience 5)
#   lambda     hybrid weight selected on validation (official grid / rule)
#   export     outputs/<Method>/<dataset>/ + predictor.json
#
# Environment:
#   EAGLE_STAGES      comma list (default negatives,structure,time,lambda,export)
#   EAGLE_PARALLEL=1  run structure and time concurrently (after negatives)
#   EAGLE_SEED        time-module seed (default 2024)
#   EAGLE_TAG         suffix for the time model / lambda files (seed runs, variants)
#   EAGLE_MAX_EPOCHS  epoch budget (default 100, the paper's)
#   EAGLE_METHOD_DIR  method folder (default outputs/EAGLE_Hybrid)
#   EAGLE_MODE        hybrid | structure | time (default hybrid)
#   EAGLE_LAMBDA_MODE fixed | online (default fixed)
#   EAGLE_GPU_ID      GPU index for the training stages (default 0)

set -euo pipefail
cd /home/user
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-1}"

DATASET="${1:-wikipedia}"
STAGES=",${EAGLE_STAGES:-negatives,structure,time,lambda,export},"
SEED="${EAGLE_SEED:-2024}"
TAG="${EAGLE_TAG:-}"
EPOCHS="${EAGLE_MAX_EPOCHS:-100}"
METHOD_DIR="${EAGLE_METHOD_DIR:-outputs/EAGLE_Hybrid}"
MODE="${EAGLE_MODE:-hybrid}"
LAMBDA_MODE="${EAGLE_LAMBDA_MODE:-fixed}"
GPU_ID="${EAGLE_GPU_ID:-0}"
LP=/home/user/method/EAGLE_upstream/link_prediction
PARAM_FILE="${LP}/hybrid_best_param/${DATASET}.json"
LOGDIR="/home/user/logs/method/${DATASET}${TAG}"
mkdir -p "${LOGDIR}" method/EAGLE_upstream/data "${LP}/hybrid_best_param/selected"

if [ ! -s "data/downloads/${DATASET}/ml_${DATASET}.csv" ]; then
  echo "Missing data/downloads/${DATASET}/ml_${DATASET}.csv; run scripts/download.sh first." >&2
  exit 1
fi
rm -rf "method/EAGLE_upstream/data/${DATASET}"
ln -s "/home/user/data/downloads/${DATASET}" "method/EAGLE_upstream/data/${DATASET}"

read -r S_TOPK S_ALPHA S_BETA T_TOPK T_FLAG T_LR T_WD T_BS < <(
  python - "${PARAM_FILE}" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
s, t = p["structure"], p["time"]
print(s["topk"], s["alpha"], s["beta"], t["topk"], t["topk_sample_flag"], t["lr"], t["wd"], t["bs"])
PY
)

cd "${LP}"
run_structure() {
  python train_structure.py --dataset_name "${DATASET}" --topk "${S_TOPK}" --alpha "${S_ALPHA}" \
    --beta "${S_BETA}" --sim mul_wo_norm --gpu "${GPU_ID}" > "${LOGDIR}/structure.log" 2>&1
}
run_time() {
  python train_time.py --dataset_name "${DATASET}" --topk "${T_TOPK}" --topk_sample_flag "${T_FLAG}" \
    --lr "${T_LR}" --weight_decay "${T_WD}" --batch_size "${T_BS}" --num_epochs "${EPOCHS}" \
    --seed "${SEED}" --tag "${TAG}" --gpu "${GPU_ID}" > "${LOGDIR}/time.log" 2>&1
}

if [[ "${STAGES}" == *",negatives,"* ]]; then
  python prepare_negatives.py --dataset_name "${DATASET}" --batch_size "${T_BS}" --gpu "${GPU_ID}" \
    > "${LOGDIR}/negatives.log" 2>&1
fi
if [ "${EAGLE_PARALLEL:-0}" = "1" ] && [[ "${STAGES}" == *",structure,"* ]] && [[ "${STAGES}" == *",time,"* ]]; then
  run_structure & SPID=$!
  run_time & TPID=$!
  wait "${SPID}"; wait "${TPID}"
else
  if [[ "${STAGES}" == *",structure,"* ]]; then run_structure; fi
  if [[ "${STAGES}" == *",time,"* ]]; then run_time; fi
fi
if [[ "${STAGES}" == *",lambda,"* ]] && [ "${MODE}" = "hybrid" ]; then
  python /home/user/method/eagle_stream/select_lambda.py --dataset "${DATASET}" --tag "${TAG}" \
    --out "${LP}/hybrid_best_param/selected/${DATASET}${TAG}.json" > "${LOGDIR}/lambda.log" 2>&1
fi
cd /home/user
if [[ "${STAGES}" == *",export,"* ]]; then
  EXTRA=()
  if [ -n "${EAGLE_STATE_FROM:-}" ]; then EXTRA+=(--state-from "${EAGLE_STATE_FROM}"); fi
  python method/eagle_stream/export.py --dataset "${DATASET}" --method-dir "${METHOD_DIR}" --tag "${TAG}" \
    --mode "${MODE}" --lambda-mode "${LAMBDA_MODE}" "${EXTRA[@]}"
fi
