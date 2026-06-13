#!/bin/bash
# Score the held-out test slice of the gym from pre-generated artifacts.
#
# Usage:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh reddit
#   bash scripts/evaluate_test.sh reddit outputs/my_method/reddit MyMethod
#
# With no method argument, this script reads scoring/scores_train.json and
# requires the held-out test pass to score the same method keys.

set -euo pipefail

cd /home/user

mkdir -p scoring

DATASET="${1:-all}"
OUTPUTS_PATH="${2:-outputs}"
METHOD_NAME="${3-}"
TRAIN_SCORES="scoring/scores_train.json"

ARGS=(
  "${DATASET}"
  "${OUTPUTS_PATH}"
  "--scores"
  "scoring/scores_test.json"
  "--train-scores"
  "${TRAIN_SCORES}"
)
if [ -n "${METHOD_NAME}" ]; then
  ARGS+=("--method-name" "${METHOD_NAME}")
fi

python eval/test/evaluate.py "${ARGS[@]}"
