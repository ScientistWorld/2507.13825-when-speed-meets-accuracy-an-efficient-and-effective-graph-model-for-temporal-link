#!/bin/bash
# Register a simple streaming baseline as a method folder under outputs/.
#
# Usage:
#   bash scripts/baseline.sh edgebank   # memorisation of past pairs
#   bash scripts/baseline.sh recency    # most recently active candidate
#   bash scripts/baseline.sh combo      # edgebank, then candidate recency
#
# Each writes outputs/<Name>/predictor.json; scripts/evaluate_train.sh and
# scripts/evaluate_test.sh then score it like any other method.  No training.

set -euo pipefail
cd /home/user

RULE="${1:?usage: bash scripts/baseline.sh edgebank|recency|combo}"
case "${RULE}" in
  edgebank) NAME=EdgeBank ;;
  recency) NAME=CandidateRecency ;;
  combo) NAME=EdgeBank_Recency ;;
  *) echo "unknown baseline ${RULE}" >&2; exit 1 ;;
esac
OUT="${BASELINE_OUTPUTS:-outputs}/${NAME}"
mkdir -p "${OUT}"
cat > "${OUT}/predictor.json" <<JSON
{
  "command": ["{python}", "baseline/heuristics/serve.py", "--rule", "${RULE}"],
  "description": "hand-written streaming baseline (${RULE})"
}
JSON
echo "registered ${OUT}"
