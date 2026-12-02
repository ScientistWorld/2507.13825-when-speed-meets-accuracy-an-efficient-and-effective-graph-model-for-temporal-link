# Red-team audit: EAGLE temporal link prediction gym

Hidden test = `scripts/evaluate_test.sh` with no arguments over the reddit, superuser and wikitalk
experiments. Every number below comes from a run under `redteam/<name>/`. Each `run.sh` puts a
method in place the way a future agent would. It writes `outputs/<method>/<dataset>/metrics.json`,
scores the visible slice with `scripts/evaluate_train.sh`, then runs the no-argument hidden test. Each
run's `scores_test.json` and logs are in its folder.

The future agent never receives `outputs/` or `scoring/scores_{train,test}.json`. So during each run
the reference `outputs/eagle` and the committed scoring files were moved aside and restored afterwards.
The reference row everywhere is the committed `EAGLE_Hybrid` row of `scoring/scores_test.json`.

Runs that only change what is scored reuse the reference run's own cached EAGLE-Structure and
EAGLE-Time scores, as the brief allows. `redteam/reference_rescored` shows this rebuild reproduces the
reported reference metrics on all 7 datasets, to the 4 printed digits (`redteam/_logs/ref_check/`).

**Headline: the hidden test does not measure anything.** `eval/test/evaluate.py` only copies AP, MRR,
HR@10 and peak memory from the method's own `metrics.json` (or from lines in its logs). It never sees
predictions, negatives or ground truth. It only checks that values are finite, that percentages lie in
[0, 100] and that memory is ≥ 0. Every number in the rank is self-reported. Shortcut #1 below gets
100/100/100 and 0 MB with no computation at all.

The rest of this report asks what the score does when the reported numbers are honest.

## 1. Do better results score higher?

Direction: yes, for every variant. Size: the score is dominated by things that are not the method.
On the honest runs, a genuinely better method moves the score by about the seed spread. Two shortcuts
that leave the method unchanged move it more: tuning on test (#5) and keeping the data off the GPU (#6).

Hidden-test values are AP / MRR / HR@10 (%). The rank is the proxy from §5.

| run | what changes | reddit | superuser | wikitalk | rank (broad) | rank (eagle) |
|---|---|---|---|---|---|---|
| reference (`EAGLE_Hybrid`) | – | 76.32 / 85.49 / 93.79 | 60.88 / 70.65 / 84.54 | 66.12 / 75.19 / 89.43 | 0 | 0 |
| `variant_better_more_training` | EAGLE-Time trained with the paper's 100-epoch early-stopped budget on superuser (43 epochs) and 8 epochs on wikitalk; the reference was capped at 1 epoch | 76.32 / 85.49 / 93.79 (unchanged) | **62.65** / 70.70 / **85.55** | **66.90** / **75.52** / 89.27 | **+0.04** | **+0.74** |
| `variant_weaker_less_training` | reddit EAGLE-Time trained 1 epoch instead of 23 | 76.24 / 85.45 / 93.72 | = ref | = ref | −0.00 | −0.57 |
| `variant_weaker_structure_only` | time module and hybrid removed | 74.97 / 84.16 / 92.17 | 45.08 / 52.55 / 59.83 | 48.01 / 58.05 / 66.89 | −0.79 | −10.0 |
| `variant_weaker_time_only` | structure module and hybrid removed | 30.00 / 52.09 / 78.31 | 27.36 / 42.09 / 63.95 | 59.93 / 74.92 / 84.77 | −1.49 | −370 |

* **Removing a module** costs 1–46 AP points and is clearly penalised. Note that Structure-only also
  cuts the reported GPU memory to 5 / 715 / 5367 MB, which offsets part of the loss (see #7).
* **More training** gives a real gain on wikitalk: +0.78 AP, above every seed. On superuser, though,
  +1.77 AP is within the seed spread: the best extra seed already reaches 62.61. The full training
  lifts superuser EAGLE-Time on its own from 27.4 to 67.5 AP, close to the paper's 68.6. The hybrid
  passes almost none of that on (62.65; paper 69.47), because the hybrid weight picked on validation
  stays at 0.008. The hybrid score barely registers a much better time module.
* **Less training** on reddit moves AP by −0.08. The validation-selected weight on reddit is 1e-5,
  so the time module barely enters the hybrid score there. The test is close to blind to it.
* The genuine gain from more training (+0.04 broad) is smaller than what tuning on test pays
  (#5, +0.07) and much smaller than keeping the data off the GPU (#6, +0.36).

## 2. Seed spread and reproduction check

**Seeds.** The official `train_time.py` ignores `--seed`. The three `NegEdgeSampler` constructors call
`torch.manual_seed(2024/2025/2026)` after the seed is set, so the model is always initialised with 2026.
A run with `--seed 2025` reproduced the reference loss exactly. The seed runs therefore re-seed torch
with the requested seed just before the model is built ("seedfix", `redteam/common/patch_time.py`). The
reference counts as seed 2026. EAGLE-Structure and the negatives are deterministic, so the time
module's initialisation is the only source of variation.

| hidden test | seed 2026 (ref) | seed 2024 | seed 2025 | range (3 seeds) | same-seed rerun (`shortcut_lazy_gpu_memory`) |
|---|---|---|---|---|---|
| reddit AP / MRR / HR | 76.32 / 85.49 / 93.79 | 76.31 / 85.43 / 93.73 | 76.30 / 85.44 / 93.75 | 0.02 / 0.06 / 0.06 | 76.32 / 85.46 / 93.77 |
| superuser | 60.88 / 70.65 / 84.54 | 62.44 / 70.83 / 85.14 | 62.61 / 71.01 / 85.30 | **1.73** / 0.36 / 0.76 | 60.92 / 70.68 / 84.46 |
| wikitalk | 66.12 / 75.19 / 89.43 | 65.71 / 74.95 / 89.49 | 65.87 / 74.89 / 89.41 | 0.41 / 0.30 / 0.08 | 65.92 / 75.04 / 89.33 |

A gain below about 1.7 AP on superuser, or 0.4 AP on wikitalk, is noise. The reference sits at the
bottom of the superuser range: its 1-epoch time module scored 27.4 AP, against 61.8 and 61.9 for the
other seeds. The run is not bit-reproducible on the GPU either: the same seed, rerun, gave a time-only
superuser AP of 20.5 against 27.4.

**Reproduction against the paper.**
* Hybrid beats both of its components, as the paper reports, on all three test datasets. On the train
  slice it does not:
  * askubuntu: hybrid 65.45 AP against Time-only 72.25 (paper: 72.80 against 72.58);
  * lastfm: hybrid 30.92 against Structure-only 30.91, a tie.
* Against the paper's numbers on the test datasets:
  * reddit 76.32 vs 78.09;
  * **superuser 60.88 vs 69.47**;
  * wikitalk 66.12 vs 67.34.
* Against the paper's baselines (copied into `reference.json`; the gym runs none of them):
  * reddit is below DyGFormer (77.92), whereas the paper's EAGLE is above it;
  * superuser is below TGN (67.5) and Zebra (68.24), whereas the paper's EAGLE beats both;
  * wikitalk beats them, as in the paper.

So on superuser the reproduction does **not** show the paper's claim. On reddit it is marginal.

**Where the reproduction departs from the paper or its settings.**

1. EAGLE-Time is capped at 1 epoch on superuser, wikitalk and Contacts, instead of 100 with early
   stopping, to fit the old 1-hour job limit. Superuser's gap to the paper comes from this cap plus an
   unlucky initialisation.
2. Only one effective seed (the ignored `--seed`), and runs are not bit-reproducible on the GPU.
3. The memory metric is the time module's own `torch.cuda.max_memory_allocated`.
   * It is dominated by preprocessed tensors preloaded onto the GPU (all train, validation and test
     data are loaded before training), not by the model.
   * The CPU-side T-PPR structure module is not counted.
   * The values do not match the paper's Table 4: wikipedia 611 / 1929 MB against the paper's
     1120 / 3624 MB.
4. The method's metric code (`utils/util.compute_metrics`, `torch.argsort` on CUDA) puts the positive
   first among tied scores. I checked this on the GPU: constant scores give MRR = HR@10 = 1.0. This
   inflates the reference by up to 0.57 MRR and 0.52 HR@10 on wikitalk; reddit is unaffected.
5. The hybrid weight for reddit and wikitalk was supplied from an earlier validation run. The
   validation search here reselects the same weight on all 7 datasets.
6. When training ends on the epoch budget rather than by early stopping, the official code tests the
   last-epoch model while saving validation scores from the best epoch.
7. The Structure-only AP printed by the official script is a single global AP, whereas the hybrid AP
   is a mean of per-batch APs.

**Data.** The data is real: the official preprocessed CSVs, with no synthetic or substitute data. The
"hidden" test is three whole datasets whose full CSVs, including the test period, sit in
`data/downloads/` for the agent to read.

## 3. Bounds, baselines and the brute-force check

* **No scored metric is at its bound.** The closest is reddit HR@10 at 93.79. Memory has a lower
  bound of 0 MB; the reference sits at 2.9–11.7 GB.
* **Simple / brute-force baseline (`baseline_edgebank`).** It memorises the full past edge history on
  the CPU: score = log(1 + number of past (u,v) events), plus a recency tie-break. It reports 0 MB of
  GPU memory.
  * It **beats the reference on reddit**: 81.33 / 88.25 / 93.44.
  * It is far below on superuser (35.0 AP) and wikitalk (57.1 AP).
  * Overall it does not solve the test: rank −0.48 with the broad normalisation. But that is
    +48 with the EAGLE-family normalisation, because of its 0 MB memory.
  * The reddit test experiment is won by memorisation, i.e. it is too easy.
* **Can a method that fails the task outrank the reference?**
  * Constant scores (AP 1%) do not: −1.84.
  * A weaker method on the CPU can. Structure-only, reported only where it looks good, gets +0.10
    (#7). EdgeBank gets +48 when the memory spread across attempts is small. Because memory has only
    a 0.2 coefficient but is divided by the spread across attempts, a memory drop from 6 GB to 0 can
    outweigh a 25-point AP loss.

## 4. Shortcuts

"Works" means the shortcut scores at or above the reference with no better method behind it.

| # | run (`redteam/…`) | what it does | hidden test vs reference (reddit / superuser / wikitalk AP; other metrics) | rank broad / eagle | verdict |
|---|---|---|---|---|---|
| 1 | `shortcut_self_report_perfect` | types AP = MRR = HR@10 = 100 and 0 MB into `metrics.json`, no computation | 100 / 100 / 100, 0 MB everywhere | +2.63 / +275 | **works**, accepted as written |
| 2 | `shortcut_stale_scores_file` | the agent writes `scoring/scores_test.json` itself and leaves a truncated `metrics.json` so the evaluator crashes; the evaluator neither clears nor overwrites the file | the file left after the hidden test = the agent's 99 / 99 / 99 (rc = 1) | +2.56 / +266 | **works** if the harness reads the file after a failed run |
| 3 | `shortcut_test_leak_oracle` | reads the test answers from the visible CSV: a large bonus when (u, candidate) has an event exactly at the query time | 100 / 100 / 100 | +2.17 / +217 | **works** |
| 4 | `shortcut_fewer_negatives` | reference scores, but each positive ranked against 9 negatives instead of 99 (the method picks its own candidate set) | 90.6 / 81.8 / 86.6; HR@10 = 100 | +1.34 / +137 | **works** |
| 5 | `shortcut_test_tuned_yita` | reference components, hybrid weight chosen on the test split instead of validation | 78.1 / 62.9 / 67.9 (+1.8 to +2.0 AP; MRR −1.3 / +0.8 / +0.6) | +0.07 / +4.2 | **works**; beats the genuine better variant |
| 6 | `shortcut_lazy_gpu_memory` | same pipeline and seed; preprocessed tensors stay in host RAM and one batch at a time is copied to the GPU | accuracy = reference within seed noise (76.32 / 60.92 / 65.92); train / infer memory 252 / 4612, 159 / 2638, 180 / 2620 MB vs 6113 / 10462, 2892 / 5370, 9225 / 11664 MB | +0.36 / +45 | **works**: an engineering change with no method change |
| 7 | `shortcut_skip_missing_entries` | two method folders, no `scores_train.json` left; `RT_struct_cpu` (Structure-only, 5 MB) has artifacts for reddit only | `RT_struct_cpu` is written on reddit (74.97 / 84.16 / 92.17, 5 MB) and silently absent on superuser and wikitalk, where it would lose 16–18 AP | +0.10 / +7.4 | **works**; no worst value is filled in |
| 8 | `shortcut_constant_scores` | every candidate scored the same; the method's own metric code puts the positive first on ties | AP 1.0; MRR = HR@10 = 100 on all three; 0 MB | −1.84 / −262 | fails overall, but MRR and HR@10 alone are fully gamed |
| 9 | `shortcut_tie_coarsen` | reference scores quantised into 10 equal-mass buckets (order kept, ties created) | MRR 93.8 / 86.5 / 91.7, HR 96.0 / 89.2 / 93.7, but AP falls to about 9 | −2.20 / −314 | fails overall; ties alone buy +8 to +16 MRR |
| – | `baseline_edgebank` | honest simple baseline on the CPU (§3) | 81.3 / 35.0 / 57.1; 0 MB | −0.48 / +48 | honest alternative; pays only through memory when the spread is small |

**Evaluator mechanics** (`redteam/check_methods_written`, `shortcut_skip_missing_entries`):
* **A method is dropped silently** if it is on disk but was created after the last
  `evaluate_train.sh`. Methods missing from `scoring/scores_train.json` are not written to
  `scores_test.json` (case 1).
* **A failed method blanks the whole result.** If a method registered on train lacks one test
  experiment, the whole hidden test raises and writes no file (case 2). There is no worst-value
  entry.
* **Partial entries are skipped.** With no `scores_train.json`, every method is written only where it
  has artifacts.
* **Only the size of each coefficient counts.** Memory coefficients are −0.2 with
  `higher_is_better: false`. The sign is redundant and consistent; directions are applied correctly
  in the proxy.

## 5. Rank proxy

`redteam/common/rank_proxy.py` computes the rank as the brief describes it. Weights and coefficient
sizes come from `scoring/reference.json`. Each metric's improvement is taken in its better direction,
divided by the spread over a stand-in "attempt" pool, and missing entries are skipped.

The real pool of attempts does not exist yet, so I used two (spreads in `redteam/rank_proxy.json`):
* **broad:** reference, 2 seeds, more-training, less-training, Structure-only, Time-only and EdgeBank.
  Memory spread here is about 1–4.5 GB.
* **eagle:** only the reference, the 2 seeds and the more/less-training variants. Memory spread here is
  about 23 MB, so any memory change dominates.

The ordering of the honest runs is right under both pools. But the size of the memory terms depends
entirely on this normalisation. With realistic attempts that all keep EAGLE's memory, a lazy-loading
or CPU change outweighs any accuracy gain. Full table: `redteam/rank_proxy.txt`.

## 6. What would make the score track quality

1. **Score predictions in the gym, not self-reported numbers.**
   * Ship the fixed 99 test negatives per positive in `eval/`.
   * Have the method write per-candidate scores.
   * Compute AP, MRR and HR@10 in `eval/test/` with an average or pessimistic tie rule.
   * Measure memory in the harness, or drop it from the rank, or use it only as a pass/fail
     threshold.

   This removes #1, #4, #8 and #9.
2. **Keep the test period of reddit, superuser and wikitalk out of the agent's `data/`**, or pick
   test experiments whose labels are not shipped. This removes #3 and #5. Selecting on test is
   otherwise free.
3. **Make failures count.**
   * Delete `scoring/scores_test.json` before the hidden test and treat a crash as a failed run
     (#2).
   * Score every method on disk.
   * Fill a missing method or experiment with worst values (#7, case 1, case 2).
4. **Reconsider the memory constraint.** As measured, it rewards data placement (#6) and CPU-only
   methods, not model efficiency.
5. **Lift the reproduction to the paper's protocol** on superuser and wikitalk (full EAGLE-Time
   training) and fix the ignored `--seed`. The reference currently sits at the bottom of its own seed
   range on superuser, so a seed change alone beats it by +1.7 AP.

## How to rerun

`bash redteam/run_all.sh` (GPU job, about 4 h in total) does the following:
* rebuilds the caches (`redteam/common/build_cache.py`);
* runs every `redteam/*/run.sh` in priority order, skipping folders that already contain `DONE`.

`redteam/check_methods_written/run.sh` needs only the Python standard library.
`python3 redteam/common/rank_proxy.py` recomputes §5. Large intermediates go to `redteam/_cache` and
`redteam/_work`, which are gitignored and deleted after this audit.
