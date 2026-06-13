# Progress

## What Works

- Paper analysis is complete for the core link-prediction claim.
- Official EAGLE code is present in `method/EAGLE_upstream`.
- `scripts/download.sh` idempotently fetches the verified Wikipedia dataset file into `data/downloads/wikipedia/ml_wikipedia.csv`.
- `scripts/method.sh` runs EAGLE-Structure, EAGLE-Time, then EAGLE-Hybrid on Wikipedia and calls `scripts/evaluate.sh`.
- `scripts/evaluate.sh` reads output logs only through `eval/parse_eagle_outputs.py` and writes `scoring/scores.json`.
- `python validate.py --reference-only` passes.

## Results

No reproduced results yet. The first GPU job will run the full Wikipedia EAGLE-Hybrid pipeline.

Reference target for the core experiment: Wikipedia EAGLE-Hybrid reports 87.02 AP, 88.19 MRR, 92.22 HR@10, 1120 MB peak training memory, and 3624 MB peak inference memory.

## Remaining

- Run the GPU job to verify the official method end to end.
- Inspect `scoring/scores.json` after the job and compare with `python validate.py --compare`.
- If the result supports the core claim, update the milestone to `core_claim`; otherwise debug and resubmit.

## Issues

- The official dataset is Google Drive hosted. The core Wikipedia file was verified and downloaded with `gdown`.
- A pre-existing `README.md` modification causes `git diff --check` to fail with an unsupported file type message; it is unrelated and not included in this work.

## Deviations from Paper

- The first reproduction targets one main dataset, Wikipedia, rather than all seven link-prediction datasets. The algorithm, split, negative sampling count, and hyperparameters follow the paper's official implementation for this dataset.
