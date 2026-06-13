#!/bin/bash
# Score the visible train slice of the gym from pre-generated artifacts.
#
# Usage:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh wikipedia
#   bash scripts/evaluate_train.sh wikipedia outputs/my_method/wikipedia MyMethod
#
# The positional shape mirrors scripts/evaluate.sh. With no method argument,
# this script enumerates method artifacts under the outputs path.

set -euo pipefail

cd /home/user

mkdir -p scoring

DATASET="${1:-all}"
OUTPUTS_PATH="${2:-outputs}"
METHOD_NAME="${3-}"

ARGS=("${DATASET}" "${OUTPUTS_PATH}" "--scores" "scoring/scores_train.json")
if [ -n "${METHOD_NAME}" ]; then
  ARGS+=("--method-name" "${METHOD_NAME}")
fi

python eval/train/evaluate.py "${ARGS[@]}"
