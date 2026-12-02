#!/bin/bash
# Standard evaluation entry point: scores every method folder under outputs/
# on the visible datasets and writes scoring/scores.json (same evaluator and
# metrics as scripts/evaluate_train.sh).
#
# Usage:
#   bash scripts/evaluate.sh                 # all visible datasets
#   bash scripts/evaluate.sh --datasets wikipedia

set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --scores scoring/scores.json --logs logs/eval_standard "$@"
