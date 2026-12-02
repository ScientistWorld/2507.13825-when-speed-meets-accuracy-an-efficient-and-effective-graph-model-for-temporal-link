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

The benchmark in this workspace uses seven temporal interaction datasets from the paper's link-prediction experiments: Wikipedia, Reddit, LastFM, AskUbuntu, SuperUser, Contacts, and WikiTalk. Interactions are split chronologically into 70% train, 15% validation, and 15% test. During test evaluation, each positive edge is ranked against 99 sampled negative destinations.

Success means assigning higher scores to future observed links than to negative candidates while keeping memory use low enough to preserve the efficiency side of the benchmark.

---

# Method

EAGLE is a lightweight temporal link prediction model with two complementary modules.

The time-aware module selects the `k_r` most recent neighbors for each node before the query time and learns a score from recent temporal interaction patterns using a small MLP-style model. The official implementation encodes recent interaction time gaps and scores source-destination pairs with an MLP-Mixer plus edge predictor.

The structure-aware module maintains top-`k_s` temporal personalized PageRank scores online. Transitions favor more recent neighbors through an exponential decay factor, and a pair's structural score is the sum of products over shared high-PPR influential nodes.

The hybrid model chooses a validation-tuned scalar weight and combines the time score with the structure score, modulating the time contribution by each endpoint's average recent interaction interval. The central claim is that this explicit combination matches or exceeds stronger temporal GNNs while using much simpler computation.

---

# Evaluation

The evaluated experiments are:

- `wikipedia_link_prediction`
- `reddit_link_prediction`
- `lastfm_link_prediction`
- `askubuntu_link_prediction`
- `superuser_link_prediction`
- `contacts_link_prediction`
- `wikitalk_link_prediction`

Metrics:
- `ap`: average precision over positive and negative edge scores.
- `mrr`: mean reciprocal rank of the true destination among one positive and 99 negative candidates.
- `hr_at_10`: hit ratio at 10 for the true destination.
- `train_peak_mem_mb` and `infer_peak_mem_mb`: peak GPU memory reported by the method run. These are constraint metrics reflecting the benchmark's efficiency requirement.

The standard evaluator is `scripts/evaluate.sh`. It reads method artifacts from a caller-specified output directory and writes `scoring/scores.json`; it does not import or call code from `method/`.

Preferred reusable artifact format:

```json
{
  "method": "MyMethod",
  "metrics": {
    "ap": 86.5,
    "mrr": 88.9,
    "hr_at_10": 94.0,
    "train_peak_mem_mb": 610.9,
    "infer_peak_mem_mb": 1929.1
  }
}
```

Metrics are percentages for `ap`, `mrr`, and `hr_at_10`, and MB for memory.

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

### Iteration 3: gpt-5.5
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 46m | **GPU**: 4.7h
- **Jobs**: 18 total (8 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 18 total (8 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 18 total (8 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 19 total (9 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 19 total (9 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 19 total (9 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

### [2026-06-13 13:49] - near_complete
- Final packaging audit passed `python validate.py --compare`.
- Updated `scripts/reproduce.sh` to run all seven completed link-prediction targets before validation.

### [2026-06-13 13:54] - near_complete
- Final verification passed `python validate.py --compare`, `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh`.
- Verified download URLs, scoring coefficients, train/test evaluator separation, artifact-based evaluation, and absence of committed-code `shared/` dependencies.
- Tightened method-agnostic documentation and recorded the remaining read-only root artifact mount issue in `VERIFICATION.md`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 19 total (9 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

### [2026-06-13 13:49] - near_complete
- Final packaging audit passed `python validate.py --compare`.
- Updated `scripts/reproduce.sh` to run all seven completed link-prediction targets before validation.

### [2026-06-13 13:54] - near_complete
- Final verification passed `python validate.py --compare`, `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh`.
- Verified download URLs, scoring coefficients, train/test evaluator separation, artifact-based evaluation, and absence of committed-code `shared/` dependencies.
- Tightened method-agnostic documentation and recorded the remaining read-only root artifact mount issue in `VERIFICATION.md`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `near_complete` | **Status**: done
- **Working time**: 22m | **GPU**: 2.0h
- **Jobs**: 21 total (10 completed, 9 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 08:12] - majority
- Continuation audit restored `majority`: five official EAGLE link-prediction datasets have completed and validate against `scoring/reference.json`.
- Confirmed the method code implements the paper's structure, time, and hybrid EAGLE stages rather than a surrogate.
- Updated the evaluator to accept a method-neutral `metrics.json` artifact for future methods while preserving the official EAGLE log parser.

### [2026-06-13 09:41] - majority
- Contacts full run timed out during EAGLE-Time epoch 38 after completing EAGLE-Structure and writing cached time preprocessing artifacts.
- Prepared a recovery job that reuses those caches and caps Contacts EAGLE-Time training to one epoch so test score generation and EAGLE-Hybrid can finish.

### [2026-06-13 10:10] - near_complete
- Contacts recovery completed successfully and wrote `contacts_link_prediction` to `scoring/scores.json`.
- Reproduced six of seven main temporal link-prediction datasets and added the verified WikiTalk dataset/reference entry for the final expansion run.

### [2026-06-13 10:35] - near_complete
- The first WikiTalk run was killed by the scheduler during EAGLE-Structure negative-cache generation, before score files were written.
- Patched the official structure implementation to concatenate cached negative batches once instead of repeatedly concatenating the growing tensor, preserving the same EAGLE computation while avoiding the large memory/time blow-up.
- Prepared a WikiTalk structure-only recovery job that reuses the 15,419 cached train-negative batches from the failed attempt.

### [2026-06-13 11:03] - near_complete
- The WikiTalk structure recovery job was killed before score files were written and advanced the train-negative cache only to batch 15,452.
- Added a consolidated memory-mapped negative matrix and progress marker to make WikiTalk structure recovery cumulative across scheduler kills instead of rereading all per-batch pickle files on every retry.

### [2026-06-13 11:22] - near_complete
- The next WikiTalk structure recovery advanced the consolidated train-negative matrix to batch 22,780 of 27,416 before Hive heartbeat writes failed with disk quota errors.
- Removed 22,780 superseded generated per-batch pickle cache files after confirming the consolidated matrix progress marker matched the file count.
- Disabled future per-batch negative pickle writes for the consolidated-cache path while preserving the official EAGLE negative sampling and T-PPR score computation.

### [2026-06-13 11:50] - near_complete
- WikiTalk EAGLE-Structure completed successfully and wrote train, validation, and 99-negative test score caches.
- Structure-only WikiTalk test metrics were AP 46.63, MRR 58.05, and HR@10 66.89, matching the paper's reported EAGLE-Structure AP and giving a valid component artifact for the final hybrid run.
- Prepared the next WikiTalk recovery job to run EAGLE-Time plus EAGLE-Hybrid with one time-training epoch and consolidated negative-matrix reuse.

### [2026-06-13 13:02] - near_complete
- WikiTalk EAGLE-Time completed one epoch and wrote validation/test time score caches.
- Time-only WikiTalk test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- Hybrid validation selected `yita=0.008`; the job timed out during hybrid test at batch 3,675 of 5,875, so the next job runs hybrid only with that selected weight.

### [2026-06-13 13:30] - near_complete
- WikiTalk EAGLE-Hybrid completed the full paper-scale 99-negative test pass and wrote `wikitalk_link_prediction` to `scoring/scores.json`.
- Final WikiTalk hybrid metrics were AP 66.12, MRR 75.19, and HR@10 89.43, compared with the paper's AP 67.34, MRR 79.15, and HR@10 90.28.
- `python validate.py --compare` passes with all seven target datasets scored.

### [2026-06-13 13:49] - near_complete
- Final packaging audit passed `python validate.py --compare`.
- Updated `scripts/reproduce.sh` to run all seven completed link-prediction targets before validation.

### [2026-06-13 13:54] - near_complete
- Final verification passed `python validate.py --compare`, `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh`.
- Verified download URLs, scoring coefficients, train/test evaluator separation, artifact-based evaluation, and absence of committed-code `shared/` dependencies.
- Tightened method-agnostic documentation and recorded the remaining read-only root artifact mount issue in `VERIFICATION.md`.

</details>


---

# Reproduction Milestones

**Current: near_complete**

## Stop Justification
- Completed at milestone `near_complete`.
