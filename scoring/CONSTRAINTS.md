# Scientist Constraints

## Data

Use the provided Wikipedia temporal interaction dataset and the same chronological 70/15/15 train/validation/test split. Do not add external graph data or use test interactions during training or validation.

## Evaluation

Use 99 negative candidates per positive test edge and report AP, MRR, and HR@10 on the same candidate ranking task. Do not modify `eval/` to import from a method implementation.

## Efficiency

Report peak training and inference memory. A higher-accuracy submission that substantially increases memory beyond the EAGLE-Hybrid reference does not satisfy the paper's core speed/efficiency claim.

## Compliance Checklist

- [ ] Uses the provided Wikipedia data only.
- [ ] Uses the fixed chronological split.
- [ ] Evaluates with 99 negatives per positive test edge.
- [ ] Writes compatible outputs for `scripts/evaluate.sh`.
- [ ] Reports memory constraints in `scoring/scores.json`.
