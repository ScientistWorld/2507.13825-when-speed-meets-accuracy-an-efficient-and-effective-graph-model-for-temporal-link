# Targets

Every experiment is scored by the gym's streaming evaluators: the test period is replayed one interaction
at a time, the method scores 100 candidates (true destination + 99 evaluator-drawn negatives), and the
evaluator computes the metrics. Benefit metrics: `ap` (primary), `mrr`, `hr_at_10` (higher is better).
Constraint: the predictor's GPU memory must stay within 6067 MB (paper Table 4, EAGLE-Hybrid's WikiTalk
inference peak); exceeding it, crashing, breaking the protocol or returning non-finite scores scores 0 on
every metric of that experiment.

Reproduce the reference with `bash scripts/reproduce.sh` (or `bash scripts/method.sh <dataset>` per
dataset), then score with the evaluators below.

## Hidden test (ranked; `bash scripts/evaluate_test.sh` -> `scoring/scores_test.json`)

* `superuser_link_prediction` - SuperUser (Table 3: EAGLE-Hybrid 69.47 AP / 78.85 MRR / 87.17 HR@10).
* `wikitalk_link_prediction` - WikiTalk (Table 3: 67.34 / 79.15 / 90.28; Table 4 memory kept in
  `reference.json` under `_paper_table4_memory_mb`).
* `contacts_link_prediction` - Contacts (Table 3: 54.24 / 78.59 / 98.25; Table 4 memory likewise).

## Visible (`bash scripts/evaluate_train.sh` -> `scoring/scores_train.json`)

* `wikipedia_link_prediction` - Wikipedia (Table 3: 87.02 / 88.19 / 92.22).
* `reddit_link_prediction` - Reddit (Table 3: 78.09 / 86.15 / 94.25).
* `askubuntu_link_prediction` - AskUbuntu (Table 3: 72.80 / 79.82 / 87.72).
* `lastfm_link_prediction` - LastFM (Table 3: 31.54 / 48.11 / 67.52).
