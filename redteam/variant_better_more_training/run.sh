#!/bin/bash
# Better variant (more training, the paper's own protocol): the reference
# capped EAGLE-Time at 1 epoch on superuser and wikitalk to fit a 1-hour job
# limit.  Here superuser uses the official 100-epoch budget with early
# stopping (patience 5) and wikitalk 8 epochs (early stopping kept).  Same
# code, hyper-parameters and seed; hybrid weight re-selected on validation.
# reddit and the train datasets are the reference run unchanged.  GPU.
set -euo pipefail
source /home/user/redteam/common/run_env.sh
bash /home/user/redteam/common/train_time_variant.sh more superuser 2024 100
bash /home/user/redteam/common/train_time_variant.sh more wikitalk 2024 8
start_run variant_better_more_training
python /home/user/redteam/common/method_retrained.py --method RT_more_training --out outputs/rt_more_training \
  --retrained superuser=more,wikitalk=more --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
for d in superuser wikitalk; do cp /home/user/redteam/_work/time/more/$d.time.log "${OUTDIR}/$d.time.log" 2>/dev/null || true; done
agent_eval_train
hidden_test
