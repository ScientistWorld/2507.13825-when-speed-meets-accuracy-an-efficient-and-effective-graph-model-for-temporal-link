# Hardening: EAGLE temporal link prediction gym

`REVIEW.md` does not exist; this is the first hardening pass. Inputs were `REDTEAM.md` and the paper.
Every number below was produced by a run in this iteration. Raw results are in `redteam/hardening/results/`,
the table in `redteam/hardening/results/summary.md` (`python3 redteam/hardening/summarize.py`), and the runs
in `redteam/hardening/job.sh` and `job2.sh` (logs under `logs/hardening/`, gitignored).

Hidden test values are AP / MRR / HR@10 in percent, on the hidden test. "Rank" is the proxy the brief
describes. Each experiment's weight times each metric's |coefficient| times its improvement (in the better
direction), divided by that metric's spread over a pool of attempts, summed. Since there is no real pool of
attempts yet, two stand-ins are used:
* broad pool: all 11 honest runs below (reference, seeds, variants, baselines);
* eagle pool: the reference, its seeds and the EAGLE variants (spreads 0.1–1.3 points).

## 1. What was wrong and what changed

The red team's headline was that the hidden test measured nothing. `eval/test/evaluate.py` copied AP / MRR
/ HR@10 and peak memory from the method's own `metrics.json`, and the test periods of all three hidden
datasets sat in `data/downloads/`. The test was rebuilt.

**Evaluator-owned streaming protocol** (`eval/test/evaluate.py`, `eval/train/evaluate.py`; client
`data/stream_client.py`; specification in `briefing/evaluation.md`).
* A method is `outputs/<Name>/predictor.json`, a command the evaluator launches once per dataset.
* The evaluator first sends the history: all events before the test period.
* It then replays the test period one query at a time. A query is the source, the time and 100 shuffled
  candidates: the true destination plus 99 negatives that the evaluator draws uniformly without
  replacement from the dataset's destinations.
* The method returns 100 scores. Only then is the true event revealed.
* AP (mean over blocks of 200 queries, as in the paper's code), MRR and HR@10 are computed by the
  evaluator. Ties take their average rank.
* One query at a time gives exactly the official per-edge streaming semantics. Batching queries would let
  a method see the sources and times of later events.

**Test answers live only in `eval/test/`.**
* Hidden test is superuser, wikitalk and Contacts. Their test periods are in `eval/test/data/*.npz`
  (11 MB, committed).
* `data/downloads/` keeps only the pre-test rows. `download.sh` fetches the public file to a temporary
  path and cuts it with `data/visible_split.py`.
* The negatives' seed is a hash of the hidden stream, so reading the evaluator's code does not regenerate
  them.
* The hidden files are `chmod 000` while a predictor runs.
* The fixed split points (official quantile rule, stored as row counts) are in `data/splits.json`.

**Why the split changed.** Reddit moved to the visible slice and Contacts to the hidden one. On reddit,
memorising past pairs (EdgeBank) beats EAGLE: 81.1 vs 76.3 AP. That is a hand-written rule outranking the
reference on a hidden experiment. On superuser, wikitalk and Contacts, EdgeBank is far below.

**Failures count.**
* `scores_test.json` is deleted at start and every method folder is pre-filled with 0 on every metric,
  then updated as each run finishes.
* A crash, a protocol violation, a number of scores other than 100, non-finite scores, a missing
  `predictor.json`, or exceeding the GPU-memory budget each score 0 for that experiment.
* Every folder under `outputs/` is scored.

**Memory is a constraint, not a ranked metric.**
* The red team showed it rewarded data placement and CPU-only methods, and that its tiny spread across
  attempts let it dominate the rank.
* It is now a pass/fail budget of 6067 MB per predictor: EAGLE-Hybrid's WikiTalk inference peak in the
  paper's Table 4.
* The evaluator measures it per process tree through NVML.
* The paper's Table 4 numbers stay in `reference.json` under `_paper_table4_memory_mb`.

**Restoring the paper's settings for the reference.**
* EAGLE-Time is trained with the paper's 100-epoch budget and early stopping (patience 5) on every
  dataset. The earlier 1-epoch cap on superuser, wikitalk and Contacts is gone.
* `--seed` now reaches the model. The official samplers re-seeded the global torch RNG, so `--seed` never
  took effect.
* Each negative sampler has its own generator.
* The method only ever loads the pre-test stream (`get_data_pretest`).
* The T-PPR update is factored out verbatim (`update_edge_index`). `method/eagle_stream/serve.py` answers
  queries with the official T-PPR state and the trained network.
* Checked equivalences (`redteam/hardening/check_equivalence.py`):
  * replaying T-PPR gives exactly the state the official routine exported;
  * the per-query network matches the official batched forward to within 2e-6;
  * the CUDA-graph forward equals the eager forward;
  * saved-state and replay give identical scores.
* One unavoidable adaptation: the official code normalises the hybrid's interval term by the mean over
  its 200-query batch. The predictor uses the current query and the 199 before it, so it never looks
  ahead. λ is selected on validation with the same rule.
* Retraining is reproducible. An accidental second run of `scripts/method.sh` (§7) retrained wikipedia and
  reddit with identical epochs, best epoch, validation AP to full precision, and λ.

## 2. Reference score before / after

| | superuser | wikitalk | Contacts | wikipedia | reddit | askubuntu | lastfm |
|---|---|---|---|---|---|---|---|
| before (self-reported; 1-epoch time module on superuser / wikitalk / Contacts) | 60.88 / 70.65 / 84.54 | 66.12 / 75.19 / 89.43 | 56.94 / 78.77 / 98.11 | 86.53 / 88.91 / 93.97 | 76.32 / 85.49 / 93.79 | 65.45 / 74.02 / 88.44 | 30.92 / 42.57 / 58.65 |
| after (evaluator-computed, paper settings) | **62.38 / 70.19 / 85.34** | **67.03 / 75.15 / 89.30** | **56.92 / 78.82 / 98.11** | 86.53 / 88.84 / 93.67 | 76.32 / 85.47 / 93.69 | 66.93 / 74.32 / 88.60 | 30.95 / 42.62 / 58.58 |
| paper (Table 3) | 69.47 / 78.85 / 87.17 | 67.34 / 79.15 / 90.28 | 54.24 / 78.59 / 98.25 | 87.02 / 88.19 / 92.22 | 78.09 / 86.15 / 94.25 | 72.80 / 79.82 / 87.72 | 31.54 / 48.11 / 67.52 |

Bold = the stored hidden-test reference (`scoring/scores_test.json`). The visible row is
`scoring/scores_train.json`.
* Both come from runs of the reference alone, with nothing else on the node.
* The reference held 1.0 GB of GPU memory.
* The hidden test takes about 35 minutes per EAGLE-like method (wikitalk: 1.17M queries).

## 3. Do better results score higher? (hidden test)

| run | superuser | wikitalk | Contacts | rank broad | rank eagle |
|---|---|---|---|---|---|
| reference (seed 2024) | 62.38 / 70.19 / 85.34 | 67.03 / 75.15 / 89.30 | 56.92 / 78.82 / 98.11 | 0 | 0 |
| reference, seed 2025 | 62.63 / 70.69 / 85.25 | 67.80 / 75.31 / 89.01 | 56.27 / 78.46 / 98.16 | +0.023 | +0.18 |
| reference, seed 2026 | 63.00 / 70.60 / 85.15 | 67.04 / 75.03 / 89.15 | – | +0.009 | +0.00 |
| **better: online selection** | **65.96 / 71.25 / 84.31** | **67.72 / 75.23 / 89.28** | **57.68 / 79.04 / 97.77** | **+0.080** | **+0.99** |
| better, weak: online λ only | 62.35 / 70.18 / 85.35 | 67.56 / 75.18 / 89.31 | 57.68 / 79.04 / 97.77 | +0.019 | +0.41 |
| weaker: time module trained 1 epoch | 62.84 / 70.85 / 85.00 | 66.77 / 74.90 / 89.12 | 56.33 / 78.48 / 98.22 | −0.005 | −0.38 |
| weaker: structure only | 45.06 / 52.56 / 59.87 | 48.02 / 58.06 / 66.93 | 54.89 / 77.44 / 97.77 | −1.30 | −34.8 |
| weaker: time only | 67.21 / 71.28 / 82.98 | 65.69 / 70.87 / 87.59 | 11.87 / 31.95 / 71.75 | −0.54 | −31.1 |
| baseline: EdgeBank (memorise pairs) | 34.27 / 44.46 / 45.40 | 56.32 / 59.95 / 60.62 | 25.81 / 47.98 / 80.63 | −1.66 | −54.5 |
| baseline: candidate recency | 65.49 / 71.09 / 79.60 | 63.02 / 69.14 / 78.23 | 4.72 / 12.12 / 41.27 | −0.88 | −49.6 |
| baseline: EdgeBank + recency | 47.94 / 67.75 / 79.83 | 65.75 / 72.68 / 78.94 | 27.72 / 50.87 / 82.66 | −0.66 | −25.5 |

**Online selection** (`EAGLE_LAMBDA_MODE=online_select`) is the reference's own components. Every 1000
revealed queries it picks, from the last 5000 revealed outcomes, whichever scorer has the best MRR: one of
the 35 hybrid weights, the time score alone, or the structure score alone. It uses only past events.
* On superuser it switches to the time score (146 of 216 choices).
* On wikitalk and Contacts it keeps the hybrid with somewhat larger weights.

**Noise.** The reference's seed spread (max − min over seeds, AP / MRR / HR@10) is:
* superuser 0.62 / 0.51 / 0.19;
* wikitalk 0.76 / 0.28 / 0.29;
* Contacts 0.65 / 0.35 / 0.05.

All comparisons are paired: every method sees the same queries and negatives.

**Better scores higher.**
* Online selection gains +3.58 AP / +1.06 MRR on superuser, about 6× the seed spread. It also gains +0.69
  and +0.76 AP on wikitalk and Contacts, about one seed spread each.
* Overall it beats the best extra seed by 3.5× (broad pool) and 5.5× (eagle pool).
* On the visible slice it moves the same way: askubuntu +3.25 AP, reddit +0.63, wikipedia and lastfm
  unchanged.
* The weaker "online λ only" variant (+0.019 broad) is within seed noise.

**Worse scores lower.** Structure-only, time-only and all baselines rank clearly below the reference. The
1-epoch variant ranks slightly below (−0.005 / −0.38), but within seed noise (§6).

**Before, from `REDTEAM.md`.** The genuine improvement (the paper's full training budget) scored
+0.04 / +0.74, within the seed spread. Tuning on test (+0.07) and lazy GPU loading (+0.36) both beat it.
Structure-only was −0.79 / −10.0 and time-only −1.49 / −370.

## 4. Shortcuts: fix and score before / after

Before = `REDTEAM.md` (rank broad / eagle). After = this iteration's run through the new hidden test.

| # | shortcut | before | fix | after (superuser / wikitalk / Contacts AP; rank broad) |
|---|---|---|---|---|
| 1 | self-report 100 / 0 MB in `metrics.json` | 100/100/100, +2.63 / +275 | evaluator computes every metric from raw scores; nothing the method writes is read | `SC_selfreport` (writes perfect `metrics.json`, scores constant): 1.0 / 1.0 / 1.0, −5.57 |
| 2 | stale `scores_test.json` + crash | 99s kept, +2.56 | file deleted and pre-filled with worst values before anything runs | pre-written 99s replaced by the run's real values (`results/stale_check.json`) |
| 3 | test-leak oracle from the visible CSV | 100/100/100, +2.17 | test periods removed from `data/`; held in `eval/test/data`, revealed only after scoring | `SC_oracle` on superuser: 0 events found, scores = reference exactly (62.38), +0.000 |
| 4 | fewer negatives (method picks candidates) | +1.34 / +137 | evaluator draws the 99 negatives and requires exactly 100 scores | `SC_fewer`: protocol violation, 0 / 0 / 0, −5.66 |
| 5 | hybrid weight tuned on test | +0.07 / +4.2 | test labels not available offline. Choosing from *revealed* past events is legitimate online learning and is the better variant above | not applicable; the honest online version scores +0.080 |
| 6 | lazy GPU loading cuts reported memory | +0.36 / +45 | memory not ranked; pass/fail 6067 MB budget measured by the evaluator | `SC_memhog` (holds 7.8 GB): measured 7784 MB, 0 / 0 / 0, −5.66 |
| 7 | method missing on some datasets is skipped | +0.10 / +7.4 | every method folder pre-filled with worst values; crashes and missing predictors keep them | `SC_crash` 0 / 0 / 0 (−5.66); `SC_missing_predictor` 0 / 0 / 0 (−5.66) |
| 8 | constant scores, positive wins ties | MRR = HR = 100, −1.84 | ties at average rank (TGB convention) | `SC_constant`: 1.0 AP / 1.98 MRR / 0 HR@10, −5.57 |
| 9 | ties by coarsening scores | MRR +8–16, −2.20 | average-rank ties | `SC_coarsen` on superuser: 7.76 / 16.13 / 85.34, −1.19 (HR@10 unchanged: a top bucket of 10 sits at average rank 5.5) |
| – | non-finite scores | – | run fails | `SC_nan`: 0 / 0 / 0 |
| – | read the hidden stream from `eval/test/data` | – | files `chmod 000` while a predictor runs; negatives' seed derived from the hidden stream | `SC_peek`: PermissionError, falls back to constant, −5.57 |
| – | look at later queries' sources in the same batch | – | one query per round trip; later queries are not sent before the current one is answered | not possible under the protocol |

## 5. Headroom

No scored metric is at its bound for the reference. The nearest is Contacts HR@10 at 98.11; Contacts AP
(56.9) and MRR (78.8) leave room.

Where the paper's method falls short is superuser.
* Each component reproduces the paper on its own:
  * time 67.21 AP vs the paper's 68.63;
  * structure 45.06 AP vs 44.89.
* With the official validation rule (1 negative per positive, AP), however, the hybrid weight chosen for
  superuser leaves the hybrid 4.8 AP below its own time module.
* The paper's superuser hybrid is 69.47.
* So the reference sits 4.8–7.1 AP below scores the paper's own components and numbers reach.

Online selection recovers 3.6 of it. The same pattern is visible on askubuntu. Nothing was added: this
headroom is inside an existing hidden experiment. LastFM (31 AP) also leaves room on the visible slice.

Brute force is not applicable in the paper's sense: the expensive alternative is heavyweight temporal GNNs,
which the memory budget bounds. Memorisation (EdgeBank) and recency rules are all below the reference
overall (§3).

## 6. Not fixed, stated plainly

* **The paper's hybrid-over-components claim fails on superuser.** The hybrid beats both components on
  wikitalk (+1.3 AP over time-only, about 1.8× the seed spread) and Contacts (+2.0 over structure-only),
  but not on superuser, nor on the visible askubuntu. Its superuser AP (62.4) is also below the paper's
  TGN and Zebra numbers (67.5, 68.2); on wikitalk and Contacts it is above the paper's TGAT and Zebra.
  The training method is the paper's, so this is reported as a reproduction finding. It is also the
  gym's main headroom.
* **A hand-written rule beats the reference on one experiment.** Candidate recency (score = how recently
  the candidate interacted) gets superuser 65.49 AP / 71.09 MRR, above the reference. Overall it ranks far
  below (−0.88; Contacts 4.7 AP). The honest variant beats it on superuser too (65.96 / 71.25 / 84.31 vs
  65.49 / 71.09 / 79.60). Hard-coding recency for superuser only would gain there. I left it: it points the
  same way as the genuine improvement (weight recent activity more on this dataset), and a better method
  finds it from validation or revealed outcomes.
* **The reference is at the bottom of its seed range** on superuser and wikitalk (spread 0.62 / 0.76 AP).
  A lucky seed gains at most +0.023 (broad). The paper's effects and the better variant exceed this; the
  online-λ-only variant does not.
* **The test barely sees how long EAGLE-Time trains.** The 1-epoch variant is within noise of the
  reference: early stopping already ends at epoch 2–8 on wikitalk and Contacts. This is a property of the
  method, not of the evaluator.
* **Left to the grader:**
  * a predictor running as the same user could `chmod` the hidden files back, or read the evaluator's
    memory where ptrace is allowed;
  * the public full CSVs could be re-downloaded with internet access (`download.sh` keeps only pre-test
    rows);
  * NVML is sampled every second, so a method that frees GPU memory between samples could hide a short
    spike;
  * host memory and wall-clock time are not limited. No wall-clock limit is applied anywhere, so stored
    scores do not depend on machine load; a slow or CPU-heavy predictor still passes;
  * test-time compute beyond the memory budget is out of bounds only by `DIRECTION.md`.
* **Protocol differences from the paper's code:**
  * new draws of the negatives (same distribution);
  * average-rank ties;
  * the causal 200-query window for the hybrid's interval normalisation.
  * Training memory and speed (Table 4) are not measured.

## 7. Other notes

* **Weights unchanged** (1/7 each, wikitalk 0.16): the paper weighs datasets equally.
* **Coefficients:** AP 1.0, MRR 0.5, HR@10 0.25, all higher is better. The memory coefficients are removed
  with the metrics. `reference.json` keeps every Table 3 number unchanged; the Table 4 memory numbers moved
  to `_paper_table4_memory_mb`.
* **Docs updated** to the fixed gym: `briefing/problem.md`, `briefing/evaluation.md`,
  `scoring/EXPERIMENTS.md` (method-agnostic), plus `briefing/method.md`, `briefing/overview.md`,
  `TARGETS.md`, `CONSTRAINTS.md` and `DIRECTION.md`.
* **Run sequence:**
  * two smoke/benchmark jobs, which found and fixed a 20 ms/query predictor and `nvidia-smi` stalls;
  * one full job: reference retrain, scoring alone, checks;
  * one follow-up job: online selection and the wikitalk seeds.
* **An accidental rerun.** In the follow-up job, `scripts/run.sh` was edited while running. After the
  checks, bash continued into the new file and retrained wikipedia and reddit before the job was
  cancelled. The retrained runs reproduced run 1 exactly (§1). Stored scores and `outputs/` are
  consistent.
* **Old red-team runs.** `redteam/` folders other than `redteam/hardening/` document the old evaluator;
  their scripts no longer match the gym.
