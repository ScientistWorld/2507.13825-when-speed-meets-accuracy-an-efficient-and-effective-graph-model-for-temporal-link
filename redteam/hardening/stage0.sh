#!/bin/bash
# One-time data preparation of the hardened gym (idempotent).
#   1. data/splits.json from the full public CSVs (official quantile rule);
#   2. eval/test/data/: test periods of superuser, wikitalk, Contacts;
#   3. data/downloads/<hidden ds>/ cut to the pre-test rows (as download.sh does);
#   4. removal of caches written by the pre-hardening pipeline.
set -euo pipefail
cd /home/user
LP=method/EAGLE_upstream/link_prediction
BK=tmp/full_backup
mkdir -p logs/hardening/markers "${BK}"
for ds in superuser wikitalk Contacts; do
  if [ ! -f "data/downloads/${ds}/.pretest_only" ] && [ ! -s "${BK}/${ds}/ml_${ds}.csv" ]; then
    mkdir -p "${BK}/${ds}"; cp "data/downloads/${ds}/ml_${ds}.csv" "${BK}/${ds}/"
  fi
done
if [ ! -f data/splits.json ]; then python data/build_splits.py data/downloads; fi
if [ ! -f eval/test/data/manifest.json ]; then python eval/test/build_hidden_data.py "${BK}"; fi
for ds in superuser wikitalk Contacts; do
  if [ ! -f "data/downloads/${ds}/.pretest_only" ]; then
    python3 data/visible_split.py cut "${ds}" "${BK}/${ds}/ml_${ds}.csv" "data/downloads/${ds}/ml_${ds}.csv"
    touch "data/downloads/${ds}/.pretest_only"
  fi
done
if [ ! -f logs/hardening/markers/caches_cleaned ]; then
  rm -rf "${LP}/time_processed_data" "${LP}/structure_score_cache" "${LP}/time_score_cache" \
    "${LP}/data/batchneg" "${LP}/saved_checkpoints" "${LP}/saved_time_models" \
    "${LP}/log_learn_structure" "${LP}/log_learn_time" "${LP}/hybrid_best_param/selected" outputs/eagle
  touch logs/hardening/markers/caches_cleaned
fi
ls -la eval/test/data data/downloads/*/
