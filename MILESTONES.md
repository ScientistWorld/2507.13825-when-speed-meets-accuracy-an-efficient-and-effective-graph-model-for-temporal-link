# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 05:20] - core_claim_plus
- Verified the official EAGLE link-prediction reproduction on Wikipedia and Reddit.
- `python validate.py --compare` passes with scores close to the paper's EAGLE-Hybrid results on both datasets.

### [2026-06-13 05:58] - core_claim_plus
- Completed the official EAGLE-Hybrid LastFM expansion run.
- `python validate.py --compare` passes with Wikipedia, Reddit, and LastFM reproduced scores.
- Added verified AskUbuntu data and benchmark metadata for a fourth official dataset run.

### [2026-06-13 06:18] - core_claim_plus
- Completed the official EAGLE-Hybrid AskUbuntu expansion run.
- `python validate.py --compare` passes with Wikipedia, Reddit, LastFM, and AskUbuntu reproduced scores.
- AskUbuntu is documented as a mixed result because EAGLE-Time is close to the paper while EAGLE-Hybrid AP is lower than reported.
- Added verified SuperUser data and benchmark metadata for another official dataset run.

### [2026-06-13 06:47] - core_claim_plus
- The first SuperUser job completed the official structure stage but was orphaned during time training.
- Queued a recovery job that reuses the SuperUser structure cache and runs the remaining official time and hybrid stages.

### [2026-06-13 07:32] - core_claim_plus
- The SuperUser recovery job was also orphaned during full time training after epoch 2.
- Queued a scaled SuperUser recovery that preserves the official EAGLE method but caps time training to one epoch so the remaining test-cache and hybrid stages can complete.
