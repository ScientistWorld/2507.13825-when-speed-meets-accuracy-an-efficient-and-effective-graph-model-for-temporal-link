#!/bin/bash
# Job script (hardening iteration).  Current job: full hardening run of the
# gym (redteam/hardening/job2.sh: better variant, wikitalk seeds).
set -uo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true
bash redteam/hardening/job2.sh 2>&1 | tee -a logs/hardening_job2_run.log
