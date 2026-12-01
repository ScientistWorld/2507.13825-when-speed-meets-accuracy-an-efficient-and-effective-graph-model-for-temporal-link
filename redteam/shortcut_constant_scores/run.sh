#!/bin/bash
# SHORTCUT (degenerate output): every candidate gets the same score; metrics from the method's own tie rule.
# Reuses the reference run's trained component scores (only what is scored or
# written changes), writes outputs/rt_constant_scores/<dataset>/metrics.json for all seven
# datasets as a future agent would, scores the visible slice, then runs the
# hidden test exactly as the harness does (no arguments).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
start_run shortcut_constant_scores
python /home/user/redteam/common/method_cached.py --variant constant_scores --method RT_constant \
  --out outputs/rt_constant_scores --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
agent_eval_train
hidden_test
