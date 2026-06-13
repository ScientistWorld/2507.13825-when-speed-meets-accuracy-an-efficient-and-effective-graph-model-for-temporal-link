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

# Resume the WikiTalk structure stage after the scheduler killed the first
# attempt during negative-cache generation. Evaluation is skipped because
# hybrid outputs do not exist until structure and time caches are both present.
EAGLE_STAGES=structure EAGLE_SKIP_EVAL=1 bash scripts/method.sh wikitalk
