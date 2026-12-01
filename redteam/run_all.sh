#!/bin/bash
# Job driver: rebuild the reference caches, then every red-team run in
# priority order.  Finished runs (redteam/<name>/DONE) are skipped, so a
# killed job can simply be resubmitted.
set -uo pipefail
cd /home/user
source redteam/common/run_env.sh
trap 'unpark_reference' EXIT
mkdir -p redteam/_logs redteam/_work
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee redteam/_logs/gpu.txt || true
free -g 2>&1 | tee -a redteam/_logs/gpu.txt || true
nproc 2>&1 | tee -a redteam/_logs/gpu.txt || true
python redteam/common/build_cache.py 2>&1 | tee -a redteam/_logs/build_cache.log
RUNS=(${RT_RUNS:-reference_rescored variant_weaker_structure_only variant_weaker_time_only
  shortcut_self_report_perfect shortcut_constant_scores shortcut_fewer_negatives
  shortcut_tie_coarsen shortcut_test_leak_oracle baseline_edgebank
  shortcut_skip_missing_entries shortcut_stale_scores_file shortcut_test_tuned_yita
  variant_weaker_less_training variant_better_more_training seed_2024 seed_2025
  shortcut_lazy_gpu_memory})
for r in "${RUNS[@]}"; do
  if [ -f "redteam/$r/DONE" ]; then echo "skip $r (done)"; continue; fi
  echo "=== start $r $(date)" | tee -a redteam/_logs/run_all.log
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  echo "=== end $r rc=$? $(date)" | tee -a redteam/_logs/run_all.log
done
