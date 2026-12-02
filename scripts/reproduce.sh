#!/bin/bash
# Reproduce the reference end to end: data, EAGLE on all seven datasets,
# visible and hidden evaluation.
#
# Assumes the container is built and runs from /home/user.  Training needs a
# GPU (about 3 GPU-hours, dominated by WikiTalk and Contacts EAGLE-Time).

set -euo pipefail
cd /home/user

bash scripts/download.sh

for dataset in wikipedia reddit lastfm askubuntu superuser Contacts wikitalk; do
  EAGLE_PARALLEL=1 bash scripts/method.sh "${dataset}"
done

bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python validate.py --compare
