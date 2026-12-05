# Evaluation

Experiments (one per dataset):

| experiment | slice | scored by |
|---|---|---|
| `wikipedia_link_prediction`, `reddit_link_prediction`, `askubuntu_link_prediction`, `lastfm_link_prediction` | visible | `scripts/evaluate_train.sh` -> `scoring/scores_train.json` (and `scripts/evaluate.sh` -> `scoring/scores.json`) |
| `superuser_link_prediction`, `wikitalk_link_prediction`, `contacts_link_prediction` | hidden test | `scripts/evaluate_test.sh` -> `scoring/scores_test.json` |

Both evaluators run with no arguments and score every method folder under `outputs/`.

## What a method provides

A folder `outputs/<MethodName>/` with `predictor.json`:

```json
{"command": ["{python}", "path/to/your_predictor.py", "--artifacts", "{method_dir}"]}
```

`{python}`, `{method_dir}` and `{root}` are substituted. The evaluator launches the command once per
dataset (working directory = workspace root) and streams the dataset to it through two pipes; stdout and
stderr are free for logging. `data/stream_client.py` implements the method side: subclass/duck-type its
handler (`start`, `history`, `observe`, `score`, `end`) and call `serve(handler)`.

Wire format (little-endian):

* evaluator -> method
  * `S` uint32 n + n bytes JSON: `dataset`, `num_candidates` (100), `max_node_id`, `n_history`, `n_queries`
  * `H` int64 n + `src[n]` int64 + `dst[n]` int64 + `ts[n]` float64 + `idx[n]` int64: history chunk (every
    event before the evaluated period, chronological; may come in several chunks)
  * `E` int64 src, int64 dst, float64 ts, int64 idx: the true event of the previous query
  * `Q` int64 src, float64 ts, `candidates[100]` int64: score the candidates as the destination of src's
    event at ts
  * `Z`: end of stream
* method -> evaluator
  * `A` uint32 n + n float64: scores for the last query (n must be 100; higher = more likely)
  * `Z`: acknowledgement

Order: `S`, `H`..., then for every query (`E`,) `Q` -> `A`, finally `Z`. The evaluated period is the
dataset's test period; the history is its train + validation periods.

## Metrics (all computed by the evaluator, in percent)

* `ap`: average precision of the scores against the true destinations, computed per block of 200
  consecutive queries (200 x 100 scores) and averaged over blocks.
* `mrr`: mean reciprocal rank of the true destination among its 100 candidates.
* `hr_at_10`: share of queries whose true destination is ranked in the top 10.

Tied scores take their average rank (constant scores give `mrr` about 2 and `ap` about 1). The 99
negatives are drawn by the evaluator, uniformly without replacement from the dataset's destinations, and
are identical for every method.

## Constraints enforced by the evaluator

A run on a dataset scores 0 on every metric if the predictor:

* crashes, breaks the protocol or returns a number of scores other than 100;
* returns a non-finite score;
* holds more than 6067 MB of GPU memory (all its processes together, sampled during the run). This is the
  efficiency budget of the benchmark.

Every method folder is pre-filled with these worst values before anything runs, and an existing score file
is discarded; a folder without a usable `predictor.json` keeps them. Nothing the method writes (for
example a metrics file) is read.

The ranking uses only `scoring/scores_test.json`; `reference.json` gives each metric's coefficient and
direction (`ap` 1.0, `mrr` 0.5, `hr_at_10` 0.25, all higher is better).
