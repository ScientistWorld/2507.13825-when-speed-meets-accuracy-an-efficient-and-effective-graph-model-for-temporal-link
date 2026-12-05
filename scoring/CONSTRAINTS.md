# Scientist Constraints

## Data

Use only the provided interaction streams in `data/downloads/` with the fixed chronological split of
`data/splits.json`. Train and select hyper-parameters on the train / validation periods. The test periods
of SuperUser, WikiTalk and Contacts are not in `data/` and must not be obtained elsewhere (for example by
re-downloading the public files); the hidden evaluator streams them to the predictor.

## Evaluation interface

A method is a folder `outputs/<MethodName>/` with a `predictor.json` launching a streaming predictor (see
`briefing/evaluation.md`, client in `data/stream_client.py`). The predictor scores the 100 candidates the
evaluator sends and may learn from every event revealed so far. It must not read evaluator files
(`eval/`), the evaluator's process or anything outside the protocol to learn about future events. Do not
modify `eval/`.

## Efficiency

The predictor (all its processes) may hold at most 6067 MB of GPU memory during a run - the paper's
peak inference memory for EAGLE on WikiTalk. A run over budget scores 0. There is no time limit, but
improvements must come from better temporal modelling, not from much larger models or test-time compute.

## Compliance Checklist

- [ ] Uses only the provided data and the fixed split; no test-period data from elsewhere.
- [ ] Ships `outputs/<MethodName>/predictor.json` and a predictor that speaks the streaming protocol.
- [ ] Uses only past (revealed) events for each query.
- [ ] Stays within the GPU-memory budget.
- [ ] Scored with `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh` without changes to `eval/`.
