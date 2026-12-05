#!/bin/bash
# Job script: reproduce the reference end to end inside the container (no
# internet; data/downloads must already hold the files scripts/download.sh
# fetches).  Trains EAGLE on all seven datasets with the paper's settings,
# then scores it with the visible and hidden evaluators.
#
# The hardening checks of this iteration are in redteam/hardening/
# (job.sh, job2.sh; results in redteam/hardening/results/).
set -euo pipefail
cd /home/user
for dataset in wikipedia reddit lastfm askubuntu superuser Contacts wikitalk; do
  EAGLE_PARALLEL=1 bash scripts/method.sh "${dataset}"
done
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
