# Scientist Constraints

## Data

Use the provided temporal interaction datasets and the same chronological 70/15/15 train/validation/test split. Do not add external graph data or use test interactions during training or validation.

## Evaluation

Use 99 negative candidates per positive test edge and report AP, MRR, and HR@10 on the same candidate ranking task. Do not modify `eval/` to import from a method implementation.

Future methods should write `<outputs-dir>/metrics.json` with percentages for `ap`, `mrr`, and `hr_at_10`, plus MB values for `train_peak_mem_mb` and `infer_peak_mem_mb`. `scripts/evaluate.sh <dataset> <outputs-dir> <method-name>` will merge that artifact into `scoring/scores.json`.

## Efficiency

Report peak training and inference memory. A higher-accuracy submission that substantially increases memory beyond the reproduced reference does not satisfy the benchmark's core efficiency requirement.

## Compliance Checklist

- [ ] Uses the provided benchmark data only.
- [ ] Uses the fixed chronological split.
- [ ] Evaluates with 99 negatives per positive test edge.
- [ ] Writes compatible outputs for `scripts/evaluate.sh`.
- [ ] Reports memory constraints in `scoring/scores.json`.
