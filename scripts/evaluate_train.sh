#!/bin/bash
# Score every method folder under outputs/ on the visible slice
# (wikipedia, reddit, askubuntu, lastfm) and write scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh
#
# Each outputs/<Method>/ must contain predictor.json, the command of a
# streaming predictor (see briefing/evaluation.md).  The evaluator replays each
# dataset's test period one query at a time and computes every metric itself.

set -euo pipefail
cd /home/user
python eval/train/evaluate.py "$@"
