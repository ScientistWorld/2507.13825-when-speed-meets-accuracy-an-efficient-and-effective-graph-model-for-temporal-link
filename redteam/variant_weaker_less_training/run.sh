#!/bin/bash
# Weaker variant (less training): EAGLE-Hybrid whose EAGLE-Time module on
# reddit is trained for 1 epoch instead of the reference's early-stopped
# 23-epoch run (official code, official hyper-parameters, same seed 2024).
# All other datasets are the reference run unchanged.  GPU.
set -euo pipefail
source /home/user/redteam/common/run_env.sh
bash /home/user/redteam/common/train_time_variant.sh less1 reddit 2024 1
start_run variant_weaker_less_training
python /home/user/redteam/common/method_retrained.py --method RT_less_training --out outputs/rt_less_training \
  --retrained reddit=less1 --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
cp /home/user/redteam/_work/time/less1/reddit.time.log "${OUTDIR}/reddit.time.log" 2>/dev/null || true
agent_eval_train
hidden_test
