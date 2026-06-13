# Evaluation

The evaluated experiments are:

- `wikipedia_link_prediction`
- `reddit_link_prediction`
- `lastfm_link_prediction`
- `askubuntu_link_prediction`
- `superuser_link_prediction`
- `contacts_link_prediction`
- `wikitalk_link_prediction`

Metrics:
- `ap`: average precision over positive and negative edge scores.
- `mrr`: mean reciprocal rank of the true destination among one positive and 99 negative candidates.
- `hr_at_10`: hit ratio at 10 for the true destination.
- `train_peak_mem_mb` and `infer_peak_mem_mb`: peak GPU memory reported by the method run. These are constraint metrics reflecting the benchmark's efficiency requirement.

The standard evaluator is `scripts/evaluate.sh`. It reads method artifacts from a caller-specified output directory and writes `scoring/scores.json`; it does not import or call code from `method/`.

Preferred reusable artifact format:

```json
{
  "method": "MyMethod",
  "metrics": {
    "ap": 86.5,
    "mrr": 88.9,
    "hr_at_10": 94.0,
    "train_peak_mem_mb": 610.9,
    "infer_peak_mem_mb": 1929.1
  }
}
```

Metrics are percentages for `ap`, `mrr`, and `hr_at_10`, and MB for memory.
