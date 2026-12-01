#!/bin/bash
# Seed-spread check: the reference EAGLE pipeline re-run with seed 2026 for the
# EAGLE-Time module on every hidden-test dataset, with the reference's own
# epoch settings (reddit 100 + early stopping, superuser 1, wikitalk 1).
# EAGLE-Structure is deterministic and the negatives are fixed, so the time
# module's initialisation is the only source of run-to-run variation.  GPU.
set -euo pipefail
source /home/user/redteam/common/run_env.sh
bash /home/user/redteam/common/train_time_variant.sh s2026 reddit 2026 100
bash /home/user/redteam/common/train_time_variant.sh s2026 superuser 2026 1
bash /home/user/redteam/common/train_time_variant.sh s2026 wikitalk 2026 1
start_run seed_2026
python /home/user/redteam/common/method_retrained.py --method RT_seed_2026 --out outputs/rt_seed_2026 \
  --retrained reddit=s2026,superuser=s2026,wikitalk=s2026 --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
for d in reddit superuser wikitalk; do cp /home/user/redteam/_work/time/s2026/$d.time.log "${OUTDIR}/$d.time.log" 2>/dev/null || true; done
agent_eval_train
hidden_test
