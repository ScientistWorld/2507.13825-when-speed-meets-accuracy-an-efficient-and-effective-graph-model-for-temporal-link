# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`: train invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for `scores_train.json` / `scores_test.json` stubs; none exist.
- Grepped for train/test cross-imports; none were present.
- Grepped active metric names for paper-agreement patterns; none were present.
- Confirmed both shell scripts pass `bash -n`.

## Changed

- Fixed the partial-metric shortcut: both train and held-out test now require every scored method artifact to include `ap`, `mrr`, `hr_at_10`, `train_peak_mem_mb`, and `infer_peak_mem_mb`. This prevents a future method from improving visible ranking metrics while omitting the memory constraints central to the paper's claim.
- Added metric value sanity checks in both slices: ranking metrics must be finite percentages in `[0, 100]`, and memory metrics must be finite non-negative MB values.
- Restricted each evaluator to its own split membership. The visible train evaluator accepts only Wikipedia, LastFM, AskUbuntu, and Contacts; the held-out test evaluator accepts only Reddit, SuperUser, and WikiTalk.
- Added `_slice` markers to generated train/test score files and per-experiment score blocks so copy-paste or artifact mixups are easier to spot.
- Added the required `description` fields for every metric in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- I did not run the evaluators or experiments in this file-editing iteration. The next runner should confirm that existing method artifacts include memory logs for all train/test datasets. The stricter check is intentional: missing memory should fail rather than silently remove the efficiency constraint.
- The split is dataset-held-out rather than edge-held-out: train covers small/social/recommendation/Q&A/contact graphs, while test holds out Reddit, SuperUser, and the largest WikiTalk scalability case. This is appropriate for EAGLE's cross-dataset effectiveness-plus-efficiency claim, but the final runner should watch for saturation on HR@10 for Contacts-like graphs.
