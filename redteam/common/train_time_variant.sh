#!/bin/bash
# Re-train the official EAGLE-Time module for one dataset in a private work
# dir (so the reference caches under method/ are never overwritten).
#   bash train_time_variant.sh <tag> <dataset> <seed> <num_epochs> [plain|lazy]
# Reads the official per-dataset hyper-parameters (hybrid_best_param/<ds>.json)
# and the reference's preprocessed recent-interval tensors (read-only).
set -euo pipefail
TAG=$1; DS=$2; SEED=$3; EPOCHS=$4; MODE=${5:-plain}
LP=/home/user/method/EAGLE_upstream/link_prediction
W=/home/user/redteam/_work/time/${TAG}
LPW=${W}/lp
DONE=${W}/${DS}.done
if [ -f "${DONE}" ]; then echo "[${TAG}/${DS}] already done"; exit 0; fi
mkdir -p "${W}/data" "${LPW}"
ln -sfn "/home/user/data/downloads/${DS}" "${W}/data/${DS}"
if [ ! -f "${LPW}/.patched" ]; then
  cp "${LP}/train_time.py" "${LPW}/train_time.py"
  rm -rf "${LPW}/utils"; mkdir -p "${LPW}/utils"
  cp "${LP}"/utils/*.py "${LPW}/utils/"
  python /home/user/redteam/common/patch_time.py "${LPW}" "${MODE}"
  ln -sfn "${LP}/time_processed_data" "${LPW}/time_processed_data"
  ln -sfn "${LP}/data" "${LPW}/data"
  touch "${LPW}/.patched"
fi
read -r TOPK FLAG LR WD BS < <(python - "${LP}/hybrid_best_param/${DS}.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))["time"]
print(p["topk"], p["topk_sample_flag"], p["lr"], p["wd"], p["bs"])
PY
)
cd "${LPW}"
echo "[${TAG}/${DS}] seed=${SEED} epochs=${EPOCHS} mode=${MODE} start $(date)"
TQDM_DISABLE=1 python train_time.py --dataset_name "${DS}" --topk "${TOPK}" \
  --topk_sample_flag "${FLAG}" --lr "${LR}" --weight_decay "${WD}" --batch_size "${BS}" \
  --num_epochs "${EPOCHS}" --seed "${SEED}" --gpu 0 > "${W}/${DS}.time.log" 2>&1
grep -q "memory_train" "${W}/${DS}.time.log"
rm -f "${LPW}"/saved_checkpoints/*.pth
touch "${DONE}"
echo "[${TAG}/${DS}] done $(date)"; grep -E "Test-Neg|Num_epochs" "${W}/${DS}.time.log" | cut -c1-300
