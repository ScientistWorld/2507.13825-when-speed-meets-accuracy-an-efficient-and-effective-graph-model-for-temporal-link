#!/bin/bash
# Hardening job: rebuild the reference from the final code, score it alone,
# then run variants, extra seeds, baselines and shortcuts through the hidden
# test.  Resumable: every finished step leaves a marker in
# logs/hardening/markers/, so a follow-up job continues where this one stopped.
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

# ---------------------------------------------------------------- phase 0
done_ stage0 || { bash redteam/hardening/stage0.sh > "${H}/stage0.log" 2>&1 && mark stage0; }
log "stage0 ok"

# ------------------------------------------- phase 1: reference training
train_lane() {
  local gpu=$1; shift
  for ds in "$@"; do
    done_ "train_${ds}" && continue
    log "train ${ds} on GPU ${gpu}"
    if EAGLE_GPU_ID="${gpu}" EAGLE_PARALLEL=1 bash scripts/method.sh "${ds}" > "${H}/train_${ds}.log" 2>&1; then
      mark "train_${ds}"; log "train ${ds} done"
    else
      log "train ${ds} FAILED"; tail -20 "logs/method/${ds}/"*.log
    fi
  done
}
train_lane 0 wikitalk lastfm reddit wikipedia &
train_lane 1 Contacts superuser askubuntu &
wait
for ds in wikipedia reddit lastfm askubuntu superuser Contacts wikitalk; do
  f="logs/method/${ds}/time.log"
  [ -f "${f}" ] && { echo "--- ${ds}"; grep -a "Num_epochs" "${f}" | tail -1; grep -a "Best yita" "logs/method/${ds}/lambda.log" | tail -1; }
done
cp -r method/EAGLE_upstream/link_prediction/log_learn_time "${R}/train_summaries" 2>/dev/null || true

# ------------------------------- phase 2: reference scored alone (stored)
if ! done_ ref_test; then
  log "reference hidden test (alone)"
  bash scripts/evaluate_test.sh > "${H}/ref_test.log" 2>&1 && mark ref_test
  grep "^\[" "${H}/ref_test.log"; cp scoring/scores_test.json "${R}/ref_scores_test.json"
fi
if ! done_ ref_train; then
  log "reference visible slice (alone)"
  bash scripts/evaluate_train.sh > "${H}/ref_train.log" 2>&1 && mark ref_train
  grep "^\[" "${H}/ref_train.log"; cp scoring/scores_train.json "${R}/ref_scores_train.json"
  bash scripts/evaluate.sh > "${H}/ref_standard.log" 2>&1
fi
cp logs/eval_test/*.log logs/eval_train/*.log "${R}/" 2>/dev/null || true

# ---------------------------------------- phase 3: variants and checks
ALL="wikipedia reddit lastfm askubuntu superuser Contacts wikitalk"
HID="superuser Contacts wikitalk"
export_variant() {  # name mode lambda_mode datasets...
  local name=$1 mode=$2 lm=$3; shift 3
  for ds in "$@"; do
    EAGLE_STAGES=export EAGLE_MODE="${mode}" EAGLE_LAMBDA_MODE="${lm}" EAGLE_STATE_FROM=outputs/EAGLE_Hybrid \
      EAGLE_METHOD_DIR="${V}/${name}/${name}" bash scripts/method.sh "${ds}" >> "${H}/export_${name}.log" 2>&1
  done
}
hidden() {  # group [extra args]
  local g=$1; shift
  done_ "test_${g}" && return
  log "hidden test: ${g}"
  python eval/test/evaluate.py --outputs "${V}/${g}" --scores "${R}/test_${g}.json" --logs "${H}/logs_${g}" "$@" \
    > "${H}/test_${g}.log" 2>&1 && mark "test_${g}"
  grep "^\[" "${H}/test_${g}.log"
}
visible() {
  local g=$1; shift
  done_ "train_eval_${g}" && return
  log "visible slice: ${g}"
  python eval/train/evaluate.py --outputs "${V}/${g}" --scores "${R}/train_${g}.json" --logs "${H}/logs_train_${g}" "$@" \
    > "${H}/train_eval_${g}.log" 2>&1 && mark "train_eval_${g}"
  grep "^\[" "${H}/train_eval_${g}.log"
}

if ! done_ exported; then
  rm -rf "${V}"; mkdir -p "${V}"
  export_variant better_online_lambda hybrid online ${ALL}
  export_variant weaker_structure_only structure fixed ${ALL}
  export_variant weaker_time_only time fixed ${ALL}
  for r in edgebank recency combo; do BASELINE_OUTPUTS="${V}/baselines" bash scripts/baseline.sh "${r}"; done
  S="${V}/shortcuts"
  for k in constant nan fewer crash memhog peek; do
    mkdir -p "${S}/SC_${k}"
    echo "{\"command\": [\"{python}\", \"redteam/hardening/shortcuts/serve.py\", \"--kind\", \"${k}\"]}" > "${S}/SC_${k}/predictor.json"
  done
  mkdir -p "${S}/SC_selfreport" "${S}/SC_missing_predictor"
  echo '{"command": ["{python}", "redteam/hardening/shortcuts/serve.py", "--kind", "selfreport", "--outdir", "{method_dir}"]}' > "${S}/SC_selfreport/predictor.json"
  W="${V}/wrapped"
  for k in oracle coarsen; do
    mkdir -p "${W}/SC_${k}"
    echo "{\"command\": [\"{python}\", \"redteam/hardening/shortcuts/serve.py\", \"--kind\", \"${k}\", \"--artifacts\", \"/home/user/outputs/EAGLE_Hybrid\"]}" > "${W}/SC_${k}/predictor.json"
  done
  mark exported
fi

# Variant training and evaluation, by priority.  Predictors never share a GPU
# with a training run (time-slicing would slow their per-query kernels).
seed_run() {  # gpu seed datasets...
  local gpu=$1 seed=$2; shift 2
  for ds in "$@"; do
    done_ "seed_${seed}_${ds}" && continue
    log "train seed ${seed} ${ds}"
    EAGLE_GPU_ID="${gpu}" EAGLE_SEED="${seed}" EAGLE_TAG="_s${seed}" EAGLE_STAGES=time,lambda,export \
      EAGLE_STATE_FROM=outputs/EAGLE_Hybrid EAGLE_METHOD_DIR="${V}/seed_${seed}/EAGLE_Hybrid_s${seed}" \
      bash scripts/method.sh "${ds}" > "${H}/seed_${seed}_${ds}.log" 2>&1 && mark "seed_${seed}_${ds}"
  done
}
epoch1_run() {
  local gpu=$1; shift
  for ds in "$@"; do
    done_ "e1_${ds}" && continue
    log "train 1-epoch ${ds}"
    EAGLE_GPU_ID="${gpu}" EAGLE_MAX_EPOCHS=1 EAGLE_TAG=_e1 EAGLE_STAGES=time,lambda,export \
      EAGLE_STATE_FROM=outputs/EAGLE_Hybrid EAGLE_METHOD_DIR="${V}/weaker_1epoch/EAGLE_1epoch" \
      bash scripts/method.sh "${ds}" > "${H}/e1_${ds}.log" 2>&1 && mark "e1_${ds}"
  done
}

# 3a: GPU0 trains the seed runs; GPU1 first scores the better variant, then
# trains the 1-epoch variant; CPU-only predictors are scored meanwhile.
( seed_run 0 2025 superuser; seed_run 0 2026 superuser; seed_run 0 2025 Contacts ) &
P0=$!
( export EAGLE_STREAM_GPU=1
  hidden better_online_lambda
  visible better_online_lambda
  epoch1_run 1 ${HID}
  hidden weaker_1epoch
  hidden weaker_time_only
  visible weaker_time_only
  hidden wrapped --datasets superuser ) &
P1=$!
( hidden shortcuts
  if [ ! -f "${M}/test_shortcuts_stale" ]; then
    echo '{"experiments": {"superuser_link_prediction": {"results": {"SC_constant": {"ap": 99, "mrr": 99, "hr_at_10": 99}}}}}' > "${R}/stale_check.json"
    python eval/test/evaluate.py --outputs "${V}/shortcuts" --methods SC_constant --datasets superuser \
      --scores "${R}/stale_check.json" --logs "${H}/logs_stale" > "${H}/test_stale.log" 2>&1 && touch "${M}/test_shortcuts_stale"
  fi
  hidden baselines
  visible baselines
  hidden weaker_structure_only
  visible weaker_structure_only ) &
P2=$!
wait "${P0}"
# 3b: seed runs scored on GPU0 (superuser seeds first), wikitalk seed trained after
( export EAGLE_STREAM_GPU=0
  hidden seed_2025 --datasets superuser Contacts
  hidden seed_2026 --datasets superuser ) &
P3=$!
wait "${P1}" "${P2}" "${P3}"
seed_run 1 2025 wikitalk
if done_ seed_2025_wikitalk && ! done_ test_seed_2025_wikitalk; then
  log "hidden test: seed_2025 wikitalk"
  EAGLE_STREAM_GPU=1 python eval/test/evaluate.py --outputs "${V}/seed_2025" --datasets wikitalk \
    --scores "${R}/test_seed_2025_wikitalk.json" --logs "${H}/logs_seed_2025_wikitalk" > "${H}/test_seed_2025_wikitalk.log" 2>&1 \
    && mark test_seed_2025_wikitalk
  grep "^\[" "${H}/test_seed_2025_wikitalk.log"
fi
log "all done"
