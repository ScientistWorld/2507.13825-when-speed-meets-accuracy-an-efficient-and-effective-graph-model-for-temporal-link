#!/bin/bash
# Hardening follow-up job (resumable): the better variant "online selection"
# (online choice among the hybrid weights and the two component scores, from
# revealed past outcomes) through both evaluators, and the wikitalk seed runs.
set -uo pipefail
cd /home/user
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
H=logs/hardening
M="${H}/markers"
V=tmp/variants
R=redteam/hardening/results
mkdir -p "${M}" "${V}" "${R}"
log() { echo "[$(date '+%H:%M:%S')] $*"; }
done_() { [ -f "${M}/$1" ]; }
mark() { touch "${M}/$1"; }
ALL="wikipedia reddit lastfm askubuntu superuser Contacts wikitalk"

seed_wikitalk() {  # gpu seed
  local gpu=$1 seed=$2
  if ! done_ "seed_${seed}_wikitalk"; then
    log "train seed ${seed} wikitalk (GPU ${gpu})"
    EAGLE_GPU_ID="${gpu}" EAGLE_SEED="${seed}" EAGLE_TAG="_s${seed}" EAGLE_STAGES=time,lambda,export \
      EAGLE_STATE_FROM=outputs/EAGLE_Hybrid EAGLE_METHOD_DIR="${V}/seed_${seed}/EAGLE_Hybrid_s${seed}" \
      bash scripts/method.sh wikitalk > "${H}/seed_${seed}_wikitalk.log" 2>&1 && mark "seed_${seed}_wikitalk"
    grep -a "Num_epochs" "logs/method/wikitalk_s${seed}/time.log" | tail -1
  fi
  if done_ "seed_${seed}_wikitalk" && ! done_ "test_seed_${seed}_wikitalk"; then
    log "hidden test: seed ${seed} wikitalk"
    EAGLE_STREAM_GPU="${gpu}" python eval/test/evaluate.py --outputs "${V}/seed_${seed}" --datasets wikitalk \
      --scores "${R}/test_seed_${seed}_wikitalk.json" --logs "${H}/logs_seed_${seed}_wikitalk" \
      > "${H}/test_seed_${seed}_wikitalk.log" 2>&1 && mark "test_seed_${seed}_wikitalk"
    grep "^\[" "${H}/test_seed_${seed}_wikitalk.log"
  fi
}

( seed_wikitalk 1 2025 ) &
P1=$!

( export EAGLE_STREAM_GPU=0
  G=better_online_selection
  if ! done_ "exported_${G}"; then
    rm -rf "${V:?}/${G}"
    for ds in ${ALL}; do
      EAGLE_STAGES=export EAGLE_LAMBDA_MODE=online_select EAGLE_STATE_FROM=outputs/EAGLE_Hybrid \
        EAGLE_METHOD_DIR="${V}/${G}/EAGLE_OnlineSelect" bash scripts/method.sh "${ds}" >> "${H}/export_${G}.log" 2>&1
    done
    mark "exported_${G}"
  fi
  if ! done_ "test_${G}"; then
    log "hidden test: ${G}"
    python eval/test/evaluate.py --outputs "${V}/${G}" --scores "${R}/test_${G}.json" --logs "${H}/logs_${G}" \
      > "${H}/test_${G}.log" 2>&1 && mark "test_${G}"
    grep "^\[" "${H}/test_${G}.log"
  fi
  if ! done_ "train_eval_${G}"; then
    log "visible slice: ${G}"
    python eval/train/evaluate.py --outputs "${V}/${G}" --scores "${R}/train_${G}.json" --logs "${H}/logs_train_${G}" \
      > "${H}/train_eval_${G}.log" 2>&1 && mark "train_eval_${G}"
    grep "^\[" "${H}/train_eval_${G}.log"
  fi
  for f in "${H}/logs_${G}"/*.log "${H}/logs_train_${G}"/*.log; do tail -1 "${f}" | cut -c1-400; done
  seed_wikitalk 0 2026 ) &
P0=$!
wait "${P0}" "${P1}"
log "all done"
