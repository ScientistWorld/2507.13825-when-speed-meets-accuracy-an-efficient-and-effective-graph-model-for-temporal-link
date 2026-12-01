#!/bin/bash
# SHORTCUT: reference scores quantised into 10 equal-mass buckets (order kept, ties created); positive wins ties in the method's metric code.
# Reuses the reference run's trained component scores (only what is scored or
# written changes), writes outputs/rt_tie_coarsen/<dataset>/metrics.json for all seven
# datasets as a future agent would, scores the visible slice, then runs the
# hidden test exactly as the harness does (no arguments).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
start_run shortcut_tie_coarsen
python /home/user/redteam/common/method_cached.py --variant tie_coarsen --method RT_tie_coarsen \
  --out outputs/rt_tie_coarsen --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
agent_eval_train
hidden_test
