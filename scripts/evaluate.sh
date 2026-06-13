#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Preferred artifact contract for future methods:
#   <outputs-dir>/metrics.json
#   {
#     "method": "MyMethod",
#     "metrics": {
#       "ap": 86.5,
#       "mrr": 88.9,
#       "hr_at_10": 94.0,
#       "train_peak_mem_mb": 610.9,
#       "infer_peak_mem_mb": 1929.1
#     }
#   }
#
# Example usage:
#   bash scripts/evaluate.sh wikipedia
#   bash scripts/evaluate.sh wikipedia outputs/my_method/wikipedia MyMethod
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user

mkdir -p scoring

DATASET="${1:-wikipedia}"
OUTPUTS_DIR="${2:-outputs/eagle/${DATASET}}"
METHOD_NAME="${3:-EAGLE_Hybrid}"
python eval/parse_eagle_outputs.py \
  --dataset "${DATASET}" \
  --outputs-dir "${OUTPUTS_DIR}" \
  --method-name "${METHOD_NAME}" \
  --scores scoring/scores.json
