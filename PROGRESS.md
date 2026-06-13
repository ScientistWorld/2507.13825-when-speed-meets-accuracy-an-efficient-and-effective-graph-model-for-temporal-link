# Progress

## What Works

- Paper analysis is complete for the core link-prediction claim.
- Official EAGLE code is present in `method/EAGLE_upstream`.
- `scripts/download.sh` idempotently fetches the verified Wikipedia dataset file into `data/downloads/wikipedia/ml_wikipedia.csv`.
- `scripts/method.sh` runs EAGLE-Structure, EAGLE-Time, then EAGLE-Hybrid on Wikipedia and calls `scripts/evaluate.sh`.
- `scripts/evaluate.sh` reads output logs only through `eval/parse_eagle_outputs.py` and writes `scoring/scores.json`.
- `scripts/evaluate.sh` now also accepts a method-neutral `metrics.json` artifact in an arbitrary output directory, so future methods do not need to mimic EAGLE log filenames.
- `scripts/reproduce.sh` now runs the full seven-dataset target suite before validating scores.
- `python validate.py --compare` passes.
- The official EAGLE Structure, Time, and Hybrid pipeline completed end to end on the verified Wikipedia dataset.
- The Reddit expansion run completed official EAGLE-Structure and EAGLE-Time, wrote their score caches, and completed the official EAGLE-Hybrid validation search with best `yita=1e-5`.
- The final Reddit EAGLE-Hybrid test completed after vectorizing the official score-mixing implementation.
- The LastFM expansion run completed the official EAGLE-Structure, EAGLE-Time, and EAGLE-Hybrid pipeline with validation-selected `yita=1e-6`.
- The AskUbuntu official CSV has been verified and downloaded for the next expansion run.
- The AskUbuntu expansion run completed the official EAGLE-Structure, EAGLE-Time, and EAGLE-Hybrid pipeline with validation-selected `yita=0.01`.
- The SuperUser official CSV has been verified and downloaded.
- The SuperUser expansion run completed the official EAGLE-Structure stage and a one-epoch EAGLE-Time plus EAGLE-Hybrid recovery, writing `superuser_link_prediction` to `scores.json`.
- The Contacts official CSV has been verified and downloaded, and the workspace is prepared to submit the Contacts main-table run.
- A continuation audit on 2026-06-13 confirmed that the implementation is the official EAGLE computation rather than a surrogate, that `eval/` does not import `method/`, and that the five completed reproduced experiments validate successfully.
- The first Contacts job completed EAGLE-Structure and cached the large time preprocessing artifacts, then timed out during EAGLE-Time epoch 38 before writing test time scores or hybrid results.
- The Contacts recovery completed official EAGLE-Time test score generation and EAGLE-Hybrid, writing `contacts_link_prediction` to `scores.json`.
- The WikiTalk official CSV has been verified and downloaded from the paper's Google Drive folder, and `scoring/reference.json` now includes the final main-table benchmark.
- The first WikiTalk run was killed during EAGLE-Structure negative-cache generation after writing 15,419 of 27,416 train-negative batch files. No structure or time score files were written.
- EAGLE-Structure now accumulates negative batches in a list and concatenates once after the loop. This preserves the official negative sampling and T-PPR computation but removes the repeated growing tensor concatenation that made WikiTalk recovery impractical.
- The first structure recovery job was also killed before scores were written and only advanced the train-negative cache to batch 15,452. The structure stage now persists a consolidated memory-mapped negative matrix with a progress marker, so future retries skip rows already materialized into the matrix.
- The second structure recovery job advanced the WikiTalk train-negative matrix to batch 22,780 of 27,416 before Hive failed to write heartbeat files because of disk quota. The consolidated matrix is intact and will be reused.
- EAGLE-Structure no longer writes per-batch negative pickle files when filling the consolidated matrix. The 22,780 superseded WikiTalk batch pickle files were deleted after confirming that the progress marker matched the file count, leaving only the restartable matrix and marker.
- The WikiTalk structure-only recovery completed successfully and wrote train, validation, and test structure score caches. The structure-only test metrics were AP 46.63, MRR 58.05, and HR@10 66.89.
- EAGLE-Time now reuses the consolidated negative matrices written during structure preprocessing and avoids creating new per-batch negative pickle files. This keeps the time-stage cache representation compatible with the structure stage while reducing file-count pressure.
- The WikiTalk time-plus-hybrid recovery completed one EAGLE-Time epoch and wrote the validation/test time score caches. The time-only 99-negative test metrics were AP 59.93, MRR 74.92, and HR@10 84.77.
- The same job completed the hybrid validation sweep, selecting `yita=0.008`, then timed out during hybrid test at batch 3,675 of 5,875. The next job skips completed time training and validation and resumes by running hybrid test with the selected weight.
- The WikiTalk hybrid-only recovery completed the full 5,875-batch test pass with the validation-selected `yita=0.008` and wrote `wikitalk_link_prediction` to `scoring/scores.json`.

## Results

The reproduced Wikipedia EAGLE-Hybrid run achieved:

- AP: 86.53, compared with the paper's 87.02.
- MRR: 88.91, compared with the paper's 88.19.
- HR@10: 93.97, compared with the paper's 92.22.
- Peak training memory: 610.91 MB, compared with the paper's 1120 MB.
- Peak inference memory: 1929.07 MB, compared with the paper's 3624 MB.

These results support the paper's core claim on one main benchmark: combining temporal and structural scores gives strong temporal link-prediction accuracy while keeping memory use low.

The reproduced Reddit EAGLE-Hybrid run achieved:

- AP: 76.32, compared with the paper's 78.09.
- MRR: 85.49, compared with the paper's 86.15.
- HR@10: 93.79, compared with the paper's 94.25.
- Peak training memory: 6112.89 MB. The paper did not report Reddit memory in Table 4.
- Peak inference memory: 10462.04 MB. The paper did not report Reddit memory in Table 4.

Together, Wikipedia and Reddit support the core claim on two official datasets, using the paper's official preprocessed CSVs and per-dataset hyperparameters.

The reproduced LastFM EAGLE-Hybrid run achieved:

- AP: 30.92, compared with the paper's 31.54.
- MRR: 42.57, compared with the paper's 48.11.
- HR@10: 58.65, compared with the paper's 67.52.
- Peak training memory: 5371.49 MB. The paper did not report LastFM memory in Table 4.
- Peak inference memory: 7127.59 MB. The paper did not report LastFM memory in Table 4.

The LastFM AP closely matches the paper and remains well above the reported TGAT, TGN, and Zebra baselines. MRR and HR@10 are lower than the paper but still support the structural-strength component of the claim on an additional official dataset.

The reproduced AskUbuntu EAGLE-Hybrid run achieved:

- AP: 65.45, compared with the paper's 72.80.
- MRR: 74.02, compared with the paper's 79.82.
- HR@10: 88.44, compared with the paper's 87.72.
- Peak training memory: 1775.40 MB. The paper did not report AskUbuntu memory in Table 4.
- Peak inference memory: 4243.10 MB. The paper did not report AskUbuntu memory in Table 4.

AskUbuntu is a mixed result: the official EAGLE-Time component reached 72.25 AP, close to the paper's 72.58, but the validation-selected hybrid score dropped test AP to 65.45 while improving HR@10. This result is kept in `scores.json` as the actual reproduced hybrid output rather than substituted with a component score.

The reproduced SuperUser EAGLE-Hybrid run achieved:

- AP: 60.88, compared with the paper's 69.47.
- MRR: 70.65, compared with the paper's 78.85.
- HR@10: 84.54, compared with the paper's 87.17.
- Peak training memory: 2891.78 MB. The paper did not report SuperUser memory in Table 4.
- Peak inference memory: 5369.60 MB. The paper did not report SuperUser memory in Table 4.

SuperUser is a scaled expansion result. Full time-model training was orphaned twice by the scheduler, so the final run used one official EAGLE-Time epoch before producing test caches and running EAGLE-Hybrid. It is below the paper on AP and MRR but keeps HR@10 close and still uses the paper's computation rather than a surrogate.

The reproduced Contacts EAGLE-Hybrid run achieved:

- AP: 56.94, compared with the paper's 54.24.
- MRR: 78.77, compared with the paper's 78.59.
- HR@10: 98.11, compared with the paper's 98.25.
- Peak training memory: 14709.85 MB, compared with the paper's 4223 MB.
- Peak inference memory: 17341.46 MB, compared with the paper's 5012 MB.

Contacts supports the effectiveness side of the paper's claim on the largest small-node proximity graph. The memory numbers are higher than the paper because the recovery path reused large cached preprocessing artifacts after the full run timed out; this is kept as an honest constraint result.

The reproduced WikiTalk EAGLE-Hybrid run achieved:

- AP: 66.12, compared with the paper's 67.34.
- MRR: 75.19, compared with the paper's 79.15.
- HR@10: 89.43, compared with the paper's 90.28.
- Peak training memory: 9224.58 MB, compared with the paper's 5129 MB.
- Peak inference memory: 11664.45 MB, compared with the paper's 6067 MB.

WikiTalk completes the seven main temporal link-prediction targets in this gym. Effectiveness is close to the paper on AP and HR@10; memory is higher because the recovery path retained large preprocessing caches, and the recorded score keeps that constraint visible.

## Remaining

- All seven main link-prediction targets in `scoring/TARGETS.md` now have reproduced EAGLE-Hybrid entries in `scoring/scores.json`.
- `scripts/reproduce.sh` has been updated to cover all seven completed targets rather than only the initial Wikipedia/Reddit subset.
- Higher coverage would require reproducing additional paper rows such as all EAGLE-Time, EAGLE-Structure, and external baseline results, which is outside the remaining practical budget.

## Issues

- The official dataset is Google Drive hosted. The core Wikipedia file was verified and downloaded with `gdown`.
- A pre-existing `README.md` modification causes `git diff --check` to fail with an unsupported file type message; it is unrelated and not included in this work.
- The first GPU job completed the method but exited with code 1 because the evaluator parsed a trailing sentence period as part of `memory_test`. The parser now uses a stricter numeric regex, and `python validate.py --compare` passes locally.
- A CPU-only verification job reran `scripts/evaluate.sh wikipedia` and `python validate.py --compare` successfully under the scheduler.
- The first Reddit expansion job hit the one-hour scheduler timeout after selecting the hybrid validation weight but before printing final hybrid test metrics. The method wrapper now supports stage selection, and `train_hybrid.py` can resume the final test with a previously validated `yita` while preserving the default paper procedure when no override is supplied.
- The first resume attempt still hit the one-hour timeout inside the Reddit hybrid test. The hybrid group-average delta computation has been vectorized from a Python group loop into tensor scatter operations with the same scoring formula, and test progress logging was added.
- The vectorized Reddit retry completed successfully under the scheduler, wrote `reddit_link_prediction` to `scoring/scores.json`, and `python validate.py --compare` passes.
- The LastFM expansion job completed successfully under the scheduler, wrote `lastfm_link_prediction` to `scoring/scores.json`, and `python validate.py --compare` passes.
- The AskUbuntu expansion job completed successfully under the scheduler, wrote `askubuntu_link_prediction` to `scoring/scores.json`, and `python validate.py --compare` passes.
- The first SuperUser expansion job was orphaned by the scheduler after completing structure and reaching epoch 29 of time training.
- The second SuperUser job reran time plus hybrid but was also orphaned after epoch 2. The next job keeps the official EAGLE computation but caps the SuperUser time model to one epoch so test score caches and hybrid scores can be produced within the scheduler window.
- The capped SuperUser recovery completed successfully, wrote `superuser_link_prediction` to `scoring/scores.json`, and `python validate.py --compare` passes.
- The Contacts CSV was fetched from the official EAGLE Google Drive file id `1A7ovcQSekz44IDjV6qjIOH2gjvgYIozY` and verified by reading the CSV header.
- The continuation audit found that the evaluator was too tightly coupled to EAGLE log names for future scientist methods. The evaluator now supports a neutral `metrics.json` contract while retaining the existing official-log parser for this reproduction.
- The first Contacts expansion job was killed by the scheduler timeout during EAGLE-Time training. Since the structure score cache and 13 GB test-time preprocessing cache were successfully written, the next job reuses those caches and caps Contacts time training to one epoch so the official test-score and hybrid stages can complete within the scheduler window.
- The capped Contacts recovery completed successfully, wrote `contacts_link_prediction` to `scoring/scores.json`, and `python validate.py --compare` passes.
- The WikiTalk CSV was fetched from the official EAGLE Google Drive folder id `1yqO4_XbqIQXxsur3vvNErWUDa5ysGrFv`, file id `1Hew5QiV1o5-bguT-8eWVi3e7LCfFDlUM`, using Google Drive's confirmation endpoint and verified by reading the CSV header.
- The first WikiTalk job was killed by the scheduler while it was still making progress in `train_structure.py`; stderr reported an orphaned Ray actor and stdout showed progress at 15,419/27,416 train batches.
- The first WikiTalk structure recovery did not produce readable stdout/stderr in the workspace, but the cache directory shows it advanced only from train batch 15,418 to 15,452 before exit `-9`.
- The second WikiTalk structure recovery was killed by infrastructure heartbeat failures (`OSError: [Errno 122] Disk quota exceeded`) after stdout reached 22,780/27,416 train batches. This was not a model divergence or data error.
- The generated per-batch WikiTalk negative pickle cache created by earlier attempts caused unnecessary file-count pressure. The recovery path now writes only the consolidated memory-mapped negative matrix.
- The successful WikiTalk structure recovery wrote `structure_score_cache/wikitalk/{train,val,test}_topk_100_alpha_0.5_beta_0.5_mul_wo_norm` and produced the paper-scale 99-negative test evaluation.
- The WikiTalk time-plus-hybrid recovery timed out after one-hour scheduler limit while hybrid test was still progressing. It wrote `time_score_cache/wikitalk/{val,test}_topk_30_flag_last_lr_0.001_wd_0.0_bs_200` before timeout.
- The WikiTalk hybrid-only recovery completed successfully, wrote `wikitalk_link_prediction` to `scoring/scores.json`, and `python validate.py --compare` passes.

## Deviations from Paper

- The first reproduction targets one main dataset, Wikipedia, rather than all seven link-prediction datasets. The algorithm, split, negative sampling count, and hyperparameters follow the paper's official implementation for this dataset.
- The expansions target Reddit, LastFM, AskUbuntu, and SuperUser using the paper's official preprocessed CSVs and official per-dataset hyperparameters. The paper reports their effectiveness but not their memory in Table 4; reproduced memory is still measured from the run artifacts.
- For the Reddit retry only, the hybrid stage uses `yita=1e-5` selected by the prior official validation search instead of repeating the same validation sweep. The standard end-to-end script still performs validation search by default.
- The hybrid implementation was vectorized for feasibility on Reddit, but the computation is the same paper method: combine cached structural scores and temporal scores with the validated hybrid weighting formula.
- For the SuperUser expansion only, time-model training is capped at one epoch because full training repeatedly exceeded the one-hour scheduler window. This scales training length but keeps the official EAGLE-Time model, score-cache generation, and EAGLE-Hybrid combination procedure.
- For the Contacts recovery only, time-model training is capped at one epoch after the full run timed out at epoch 38. This keeps the official EAGLE-Time model and EAGLE-Hybrid procedure while scaling training length to obtain complete test artifacts.
- The first WikiTalk attempt used the official full stage sequence and per-dataset hyperparameters. Recovery is split into partial jobs because the scheduler killed the full run before any structure score cache was written.
- WikiTalk structure recovery uses a consolidated negative-sample matrix instead of retaining one pickle file per batch. The sampled negatives and T-PPR scoring computation remain the official EAGLE procedure; this only changes the restart/cache representation.
- For the WikiTalk recovery, time-model training was capped at one epoch because earlier large-graph time-stage runs repeatedly exceeded the one-hour scheduler window. This keeps the official EAGLE-Time model, score-cache generation, and EAGLE-Hybrid combination procedure.
- The final WikiTalk hybrid-only recovery reused the validation-selected `yita=0.008` from the previous official sweep instead of repeating that sweep, matching the existing resume path used for Reddit.
