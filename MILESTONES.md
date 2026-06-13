# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-13 02:49] - core_claim
- Verified the evaluator and score comparison in a CPU-only scheduler job with exit code 0.
- Added the official Reddit preprocessed CSV and reference targets for an expansion run.
- Updated the method wrapper to use the official per-dataset hyperparameter files.

### [2026-06-13 04:00] - core_claim
- The first Reddit expansion job reached the scheduler timeout after completing official structure/time stages and hybrid validation search.
- Confirmed Reddit caches are present for structure and time scores.
- Added stage-selective method execution and a hybrid resume option using the previously validated `yita=1e-5`, then prepared a retry for the final Reddit hybrid test.

### [2026-06-13 05:00] - core_claim
- The first Reddit hybrid resume job also reached the scheduler timeout before final test metrics.
- Vectorized the hybrid test's group-average time-delta computation while preserving the paper's score combination formula.
- Kept the retry focused on cached Reddit hybrid scoring and evaluation.

### [2026-06-13 05:28] - core_claim_plus
- Completed the official EAGLE-Hybrid test on Reddit using cached official EAGLE-Structure and EAGLE-Time scores and the previously validated `yita=1e-5`.
- Reproduced Reddit at 76.32 AP, 85.49 MRR, and 93.79 HR@10, close to the paper's 78.09 AP, 86.15 MRR, and 94.25 HR@10.
- `scoring/scores.json` now contains both Wikipedia and Reddit link-prediction experiments, and `python validate.py --compare` passes.

## Stop Justification
- Stopping at `core_claim_plus`: the paper's core claim has been reproduced on two official datasets with the actual EAGLE algorithm, reusable scripts, packaged environment files, and passing validation. Remaining datasets are straightforward extensions but would require additional download/run iterations.
