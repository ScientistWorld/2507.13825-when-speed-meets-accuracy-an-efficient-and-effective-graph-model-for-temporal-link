#!/bin/bash
# Job script (hardening iteration).  Current job: smoke test of the hardened
# pipeline on a 1-hour test node (see redteam/hardening/smoke.sh).
set -uo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true
bash redteam/hardening/smoke.sh 2>&1 | tee logs/hardening_smoke_run.log
