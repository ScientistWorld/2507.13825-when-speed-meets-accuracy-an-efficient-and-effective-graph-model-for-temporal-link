# Overview

- **Paper ID:** 2507.13825
- **Title:** When Speed meets Accuracy: an Efficient and Effective Graph Model for Temporal Link Prediction
- **Domain:** Temporal graphs / link prediction
- **TL;DR:** EAGLE combines recent temporal neighbors with temporal personalized PageRank structure to predict future links accurately with lightweight computation.

## Short Summary

The paper studies temporal link prediction in dynamic graphs and asks whether complex temporal GNN architectures are necessary. It proposes EAGLE, which combines short-term recency and long-term structural influence with a simple adaptive hybrid score. The main experiments show competitive or better AP, MRR, and HR@10 than temporal GNN baselines while using much less time and memory.

## Key Results

- On Wikipedia link prediction, EAGLE-Hybrid reports 87.02 AP, 88.19 MRR, and 92.22 HR@10.
- On LastFM link prediction, EAGLE-Hybrid reports 31.54 AP, 48.11 MRR, and 67.52 HR@10.
- On AskUbuntu link prediction, EAGLE-Hybrid reports 72.80 AP, 79.82 MRR, and 87.72 HR@10.
- On SuperUser link prediction, EAGLE-Hybrid reports 69.47 AP, 78.85 MRR, and 87.17 HR@10.
- On the same setting, EAGLE-Hybrid reports 1120 MB peak training memory and 3624 MB peak inference memory.

---

# Problem Definition

The task is transductive temporal link prediction on a continuous-time dynamic graph. The input is a chronologically ordered stream of interactions `(source, destination, timestamp, edge_id, label)`. Given historical interactions before a test timestamp, a method must score the observed positive destination for each source against sampled negative destinations.

The core benchmark in this workspace uses the Wikipedia temporal interaction dataset from the paper's link-prediction experiments. Interactions are split chronologically into 70% train, 15% validation, and 15% test. During test evaluation, each positive edge is ranked against 99 sampled negative destinations.

Success means assigning higher scores to future observed links than to negative candidates while keeping the method lightweight enough to preserve the paper's efficiency claim.

---

# Method

EAGLE is a lightweight temporal link prediction model with two complementary modules.

The time-aware module selects the `k_r` most recent neighbors for each node before the query time and learns a score from recent temporal interaction patterns using a small MLP-style model. The official implementation encodes recent interaction time gaps and scores source-destination pairs with an MLP-Mixer plus edge predictor.

The structure-aware module maintains top-`k_s` temporal personalized PageRank scores online. Transitions favor more recent neighbors through an exponential decay factor, and a pair's structural score is the sum of products over shared high-PPR influential nodes.

The hybrid model chooses a validation-tuned scalar weight and combines the time score with the structure score, modulating the time contribution by each endpoint's average recent interaction interval. The central claim is that this explicit combination matches or exceeds stronger temporal GNNs while using much simpler computation.

---

# Evaluation

The core experiment is `wikipedia_link_prediction`.

Metrics:
- `ap`: average precision over positive and negative edge scores.
- `mrr`: mean reciprocal rank of the true destination among one positive and 99 negative candidates.
- `hr_at_10`: hit ratio at 10 for the true destination.
- `train_peak_mem_mb` and `infer_peak_mem_mb`: peak GPU memory reported by the method run. These are constraint metrics reflecting the paper's efficiency claim.

The standard evaluator is `scripts/evaluate.sh`. It reads method artifacts from `outputs/eagle/<dataset>/` and writes `scoring/scores.json`; it does not import or call code from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 22m | **GPU**: 2.2h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 52m | **GPU**: 2.6h
- **Jobs**: 10 total (5 completed, 5 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-13 07:59] - majority
- Completed the capped official EAGLE-Time plus EAGLE-Hybrid SuperUser run and added `superuser_link_prediction` to `scores.json`.
- `python validate.py --compare` passes with five official datasets scored: Wikipedia, Reddit, LastFM, AskUbuntu, and SuperUser.
- SuperUser is documented as a scaled expansion because full time training repeatedly exceeded the scheduler window; the method computation and evaluation protocol remain the paper's.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
