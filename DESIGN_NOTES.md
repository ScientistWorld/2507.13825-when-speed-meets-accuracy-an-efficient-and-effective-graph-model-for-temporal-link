# Train/Test Evaluation Design Notes (after hardening)

* Both slices use the same streaming protocol (`data/stream_client.py`, `briefing/evaluation.md`): the
  evaluator replays a dataset's test period one query at a time (source, time, 100 shuffled candidates =
  true destination + 99 evaluator-drawn negatives), the method's predictor returns 100 scores, the true
  event is revealed afterwards, and the evaluator computes AP (mean of per-200-query-block AP), MRR and
  HR@10 (ties at average rank).
* Visible slice (`eval/train/evaluate.py`, `scripts/evaluate_train.sh` -> `scoring/scores_train.json`, and
  `scripts/evaluate.sh` -> `scoring/scores.json`): wikipedia, reddit, askubuntu, lastfm.
* Hidden test (`eval/test/evaluate.py`, `scripts/evaluate_test.sh` -> `scoring/scores_test.json`):
  superuser, wikitalk, Contacts. Their test periods exist only in `eval/test/data/`; `data/downloads/`
  holds their pre-test rows (`data/splits.json`, `data/visible_split.py`).
* `eval/train` and `eval/test` share no code; neither imports `method/`. Both score every folder under
  `outputs/` that holds a `predictor.json`, pre-filling every method with 0 on every metric; crashes,
  protocol violations, non-finite scores and GPU memory above 6067 MB (NVML, per predictor process tree)
  keep 0.
* Memory is a pass/fail budget, not a ranked metric. Details and the checks behind every choice:
  `HARDENING.md`.
