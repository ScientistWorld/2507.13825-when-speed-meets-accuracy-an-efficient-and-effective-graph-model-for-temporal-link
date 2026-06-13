# Progress

## What Works

- Paper analysis is complete for the core link-prediction claim.
- Official EAGLE code is present in `method/EAGLE_upstream`.
- `scripts/download.sh` idempotently fetches the verified Wikipedia dataset file into `data/downloads/wikipedia/ml_wikipedia.csv`.
- `scripts/method.sh` runs EAGLE-Structure, EAGLE-Time, then EAGLE-Hybrid on Wikipedia and calls `scripts/evaluate.sh`.
- `scripts/evaluate.sh` reads output logs only through `eval/parse_eagle_outputs.py` and writes `scoring/scores.json`.
- `python validate.py --compare` passes.
- The official EAGLE Structure, Time, and Hybrid pipeline completed end to end on the verified Wikipedia dataset.
- The Reddit expansion run completed official EAGLE-Structure and EAGLE-Time, wrote their score caches, and completed the official EAGLE-Hybrid validation search with best `yita=1e-5`.
- The final Reddit EAGLE-Hybrid test completed after vectorizing the official score-mixing implementation.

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

## Remaining

- Additional datasets from the paper remain for higher milestones: Contacts, Superuser, AskUbuntu, and Wikitalk.
- LastFM has been added to the benchmark definition and downloaded from the official EAGLE Drive file. A GPU job is being submitted to run the official EAGLE pipeline on it.

## Issues

- The official dataset is Google Drive hosted. The core Wikipedia file was verified and downloaded with `gdown`.
- A pre-existing `README.md` modification causes `git diff --check` to fail with an unsupported file type message; it is unrelated and not included in this work.
- The first GPU job completed the method but exited with code 1 because the evaluator parsed a trailing sentence period as part of `memory_test`. The parser now uses a stricter numeric regex, and `python validate.py --compare` passes locally.
- A CPU-only verification job reran `scripts/evaluate.sh wikipedia` and `python validate.py --compare` successfully under the scheduler.
- The first Reddit expansion job hit the one-hour scheduler timeout after selecting the hybrid validation weight but before printing final hybrid test metrics. The method wrapper now supports stage selection, and `train_hybrid.py` can resume the final test with a previously validated `yita` while preserving the default paper procedure when no override is supplied.
- The first resume attempt still hit the one-hour timeout inside the Reddit hybrid test. The hybrid group-average delta computation has been vectorized from a Python group loop into tensor scatter operations with the same scoring formula, and test progress logging was added.
- The vectorized Reddit retry completed successfully under the scheduler, wrote `reddit_link_prediction` to `scoring/scores.json`, and `python validate.py --compare` passes.

## Deviations from Paper

- The first reproduction targets one main dataset, Wikipedia, rather than all seven link-prediction datasets. The algorithm, split, negative sampling count, and hyperparameters follow the paper's official implementation for this dataset.
- The next expansion targets Reddit using the paper's official preprocessed CSV and official per-dataset hyperparameters. The paper reports Reddit effectiveness but not Reddit memory in Table 4; reproduced memory will still be measured from the run artifacts.
- For the Reddit retry only, the hybrid stage uses `yita=1e-5` selected by the prior official validation search instead of repeating the same validation sweep. The standard end-to-end script still performs validation search by default.
- The hybrid implementation was vectorized for feasibility on Reddit, but the computation is the same paper method: combine cached structural scores and temporal scores with the validated hybrid weighting formula.
