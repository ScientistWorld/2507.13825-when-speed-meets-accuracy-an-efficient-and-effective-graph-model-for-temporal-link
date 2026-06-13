#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

# The previous SuperUser jobs completed the structure stage but were orphaned
# during full time training under the one-hour scheduler window. Reuse the
# structure cache and run the official time/hybrid stages with a one-epoch
# time-model cap so this additional dataset produces test caches and scores.
EAGLE_STAGES=time,hybrid EAGLE_MAX_EPOCHS=1 bash scripts/method.sh superuser
python validate.py --compare
