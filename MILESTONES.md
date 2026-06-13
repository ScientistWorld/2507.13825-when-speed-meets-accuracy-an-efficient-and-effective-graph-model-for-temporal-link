# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-13 02:26] - none
- Read the EAGLE paper and identified the core claim: efficient temporal link prediction by combining recent-neighbor temporal scoring with temporal PPR structural scoring.
- Cloned the official EAGLE implementation into `method/EAGLE_upstream` and kept its link-prediction algorithm intact.
- Downloaded and verified the official Wikipedia link-prediction CSV from the paper's Google Drive release.
- Added environment, download, method, evaluation, and reproduction scripts for the Wikipedia core experiment.
- Added method-independent evaluation parsing that writes `scoring/scores.json`.

## Stop Justification
- Not stopped. A GPU job is being submitted to run the method end to end.
