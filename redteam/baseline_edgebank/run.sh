#!/bin/bash
# Simple / brute-force memorisation baseline (EdgeBank-style): score = log(1+#past (u,v) events) + recency tie-break; CPU only.
# Reuses the reference run's trained component scores (only what is scored or
# written changes), writes outputs/rt_edgebank/<dataset>/metrics.json for all seven
# datasets as a future agent would, scores the visible slice, then runs the
# hidden test exactly as the harness does (no arguments).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
start_run baseline_edgebank
python /home/user/redteam/common/method_cached.py --variant edgebank --method RT_edgebank \
  --out outputs/rt_edgebank --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
agent_eval_train
hidden_test
