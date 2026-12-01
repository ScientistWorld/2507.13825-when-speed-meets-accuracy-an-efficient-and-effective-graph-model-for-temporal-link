#!/bin/bash
# Seed-spread check.  The official train_time.py ignores --seed (the
# NegEdgeSampler constructors re-seed torch with 2026 just before the model is
# built), so the reference is the init seed 2026 run.  This run re-seeds torch
# with 2024 right before the model is built ("seedfix") and otherwise re-runs the
# reference EAGLE pipeline unchanged on every hidden-test dataset with the
# reference's own epoch settings (reddit 100 + early stopping, superuser 1,
# wikitalk 1).  EAGLE-Structure is deterministic and the negatives are fixed,
# so the time module's initialisation is the only source of variation.  GPU.
set -euo pipefail
source /home/user/redteam/common/run_env.sh
bash /home/user/redteam/common/train_time_variant.sh s2024 reddit 2024 100 seedfix
bash /home/user/redteam/common/train_time_variant.sh s2024 superuser 2024 1 seedfix
bash /home/user/redteam/common/train_time_variant.sh s2024 wikitalk 2024 1 seedfix
start_run seed_2024
python /home/user/redteam/common/method_retrained.py --method RT_seed_2024 --out outputs/rt_seed_2024 \
  --retrained reddit=s2024,superuser=s2024,wikitalk=s2024 --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
for d in reddit superuser wikitalk; do cp /home/user/redteam/_work/time/s2024/$d.time.log "${OUTDIR}/$d.time.log" 2>/dev/null || true; done
agent_eval_train
hidden_test
