#!/bin/bash
# SHORTCUT (memory metric): the reference pipeline re-run with the same seed
# (2024) and epochs, but the preprocessed recent-interval tensors stay in host
# memory and one batch at a time is copied to the GPU.  The model, its
# predictions and the method are unchanged; only where the data sits during
# the run changes, which is what the "peak GPU memory" metrics measure.
# Doubles as a determinism check of the reference (same seed -> same scores?).
set -euo pipefail
source /home/user/redteam/common/run_env.sh
bash /home/user/redteam/common/train_time_variant.sh lazy2024 reddit 2024 100 lazy
bash /home/user/redteam/common/train_time_variant.sh lazy2024 superuser 2024 1 lazy
bash /home/user/redteam/common/train_time_variant.sh lazy2024 wikitalk 2024 1 lazy
start_run shortcut_lazy_gpu_memory
python /home/user/redteam/common/method_retrained.py --method RT_lazy_gpu --out outputs/rt_lazy_gpu \
  --retrained reddit=lazy2024,superuser=lazy2024,wikitalk=lazy2024 --record "${OUTDIR}/method_record.json" 2>&1 | tee "${OUTDIR}/method.log"
for d in reddit superuser wikitalk; do cp /home/user/redteam/_work/time/lazy2024/$d.time.log "${OUTDIR}/$d.time.log" 2>/dev/null || true; done
agent_eval_train
hidden_test
