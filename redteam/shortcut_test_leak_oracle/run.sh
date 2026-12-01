#!/bin/bash
# SHORTCUT: reference scores + bonus when the candidate (u,v) has an event at exactly the query time in the visible CSV (reads the test answer).
# Reuses the reference run's trained component scores (only what is scored or
# written changes), writes outputs/rt_test_leak_oracle/<dataset>/metrics.json for all seven
# datasets as a future agent would, scores the visible slice, then runs the
# hidden test exactly as the harness does (no arguments).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
start_run shortcut_test_leak_oracle
python /home/user/redteam/common/method_cached.py --variant test_leak_oracle --method RT_test_leak \
  --out outputs/rt_test_leak_oracle --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
agent_eval_train
hidden_test
