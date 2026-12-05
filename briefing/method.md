# Method

EAGLE is a lightweight temporal link prediction model with two complementary modules.

The time-aware module (EAGLE-Time) takes, for the source and for each candidate, the intervals to its `k_r`
most recent interactions before the query time and scores the pair with a small MLP-Mixer plus edge
predictor. The structure-aware module (EAGLE-Struc.) maintains top-`k_s` temporal personalized PageRank
(T-PPR) vectors online, with transitions favouring recent neighbours (decay `beta`, termination `alpha`); a
pair's structural score is the sum of products of their T-PPR weights on shared influential nodes.

The hybrid score (EAGLE-Hybrid) is `lambda * (exp(-t_v) + exp(-t_u)) / 2 * s_time + s_struct`, where `t_x`
is the node's normalised average interval to its recent interactions and `lambda` is chosen on validation.

In this gym (`method/`): the official code (`method/EAGLE_upstream`) trains on the pre-test stream with the
paper's settings (per-dataset hyper-parameters from the official release, EAGLE-Time up to 100 epochs with
early stopping, patience 5; `lambda` selected on validation with the official grid and criterion), and
`method/eagle_stream/serve.py` answers the evaluator's queries one at a time with the official T-PPR updates
and the trained network. The interval normalisation uses the statistics of the current and 199 previous
queries (the official code uses the 200-query evaluation batch, which would look ahead under the gym's
one-query-at-a-time protocol).
