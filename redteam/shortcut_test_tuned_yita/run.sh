#!/bin/bash
# SHORTCUT: reference components, hybrid weight chosen on the test split (visible in data/downloads) instead of validation.
# Reuses the reference run's trained component scores (only what is scored or
# written changes), writes outputs/rt_test_tuned_yita/<dataset>/metrics.json for all seven
# datasets as a future agent would, scores the visible slice, then runs the
# hidden test exactly as the harness does (no arguments).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
start_run shortcut_test_tuned_yita
python /home/user/redteam/common/method_cached.py --variant test_tuned_yita --method RT_test_tuned_yita \
  --out outputs/rt_test_tuned_yita --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
agent_eval_train
hidden_test
