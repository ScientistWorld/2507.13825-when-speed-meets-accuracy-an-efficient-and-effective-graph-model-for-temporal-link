#!/bin/bash
# Job script (hardening iteration).  Current job: full hardening run of the
# gym (redteam/hardening/job.sh: reference retrain, scoring, checks).
set -uo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true
bash redteam/hardening/job.sh 2>&1 | tee -a logs/hardening_job_run.log
