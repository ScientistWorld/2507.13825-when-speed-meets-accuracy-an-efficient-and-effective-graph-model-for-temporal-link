# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 02:26] - none
- Read the EAGLE paper and identified the core claim: efficient temporal link prediction by combining recent-neighbor temporal scoring with temporal PPR structural scoring.
- Cloned the official EAGLE implementation into `method/EAGLE_upstream` and kept its link-prediction algorithm intact.
- Downloaded and verified the official Wikipedia link-prediction CSV from the paper's Google Drive release.
- Added environment, download, method, evaluation, and reproduction scripts for the Wikipedia core experiment.
- Added method-independent evaluation parsing that writes `scoring/scores.json`.

### [2026-06-13 02:46] - core_claim
- Ran the official EAGLE Structure, Time, and Hybrid pipeline end to end on the verified Wikipedia dataset.
- Parsed the method's generated logs into `scoring/scores.json`.
- Reproduced Wikipedia EAGLE-Hybrid at 86.53 AP, 88.91 MRR, and 93.97 HR@10, close to or above the paper's reported 87.02 AP, 88.19 MRR, and 92.22 HR@10.
- Measured peak memory at 610.91 MB training and 1929.07 MB inference, below the paper's reported memory constraints.
- `python validate.py --compare` passes.

## Stop Justification
- Not stopped. A CPU-only verification job is being submitted to confirm the fixed evaluator exits cleanly under the scheduler.
