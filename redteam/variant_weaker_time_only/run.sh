#!/bin/bash
# Weaker variant (key idea removed): EAGLE-Time alone, no structure module and no hybrid.
# Reuses the reference run's trained component scores (only what is scored or
# written changes), writes outputs/rt_time_only/<dataset>/metrics.json for all seven
# datasets as a future agent would, scores the visible slice, then runs the
# hidden test exactly as the harness does (no arguments).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
start_run variant_weaker_time_only
python /home/user/redteam/common/method_cached.py --variant time_only --method RT_time_only \
  --out outputs/rt_time_only --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
agent_eval_train
hidden_test
