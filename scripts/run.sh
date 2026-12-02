#!/bin/bash
# Job script (hardening iteration).  Current job: speed benchmark of the hardened
# pipeline on a 1-hour test node (redteam/hardening/bench.sh).
set -uo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true
bash redteam/hardening/bench.sh 2>&1 | tee logs/hardening_bench_run.log
