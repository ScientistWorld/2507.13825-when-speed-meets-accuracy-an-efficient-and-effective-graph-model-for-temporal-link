#!/bin/bash
# Hidden test: score every method folder under outputs/ on the held-out test
# periods (superuser, wikitalk, Contacts) and write scoring/scores_test.json.
#
# Usage:
#   bash scripts/evaluate_test.sh
#
# Runs with no arguments.  Existing scoring/scores_test.json is discarded,
# every method is pre-filled with worst values, then each predictor is
# streamed the hidden test events one query at a time.

set -euo pipefail
cd /home/user
python eval/test/evaluate.py "$@"
