#!/bin/bash
# Reference EAGLE-Hybrid recomputed from its own cached Structure/Time scores with the validation-selected weight (reproduction check of the reported numbers).
# Reuses the reference run's trained component scores (only what is scored or
# written changes), writes outputs/rt_reference_rescored/<dataset>/metrics.json for all seven
# datasets as a future agent would, scores the visible slice, then runs the
# hidden test exactly as the harness does (no arguments).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
start_run reference_rescored
python /home/user/redteam/common/method_cached.py --variant reference_rescored --method RT_reference_rescored \
  --out outputs/rt_reference_rescored --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
agent_eval_train
hidden_test
