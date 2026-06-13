# Evaluation

The core experiment is `wikipedia_link_prediction`.

Metrics:
- `ap`: average precision over positive and negative edge scores.
- `mrr`: mean reciprocal rank of the true destination among one positive and 99 negative candidates.
- `hr_at_10`: hit ratio at 10 for the true destination.
- `train_peak_mem_mb` and `infer_peak_mem_mb`: peak GPU memory reported by the method run. These are constraint metrics reflecting the paper's efficiency claim.

The standard evaluator is `scripts/evaluate.sh`. It reads method artifacts from `outputs/eagle/<dataset>/` and writes `scoring/scores.json`; it does not import or call code from `method/`.
