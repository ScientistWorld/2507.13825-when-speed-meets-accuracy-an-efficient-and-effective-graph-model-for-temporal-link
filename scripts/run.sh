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

# Reuse completed WikiTalk structure/time caches and the validation-selected
# hybrid weight from the previous run. This skips the already-completed time
# stage and validation sweep, then evaluates the final hybrid test output.
EAGLE_STAGES=hybrid EAGLE_HYBRID_YITA=0.008 bash scripts/method.sh wikitalk
