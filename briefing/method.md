# Method

EAGLE is a lightweight temporal link prediction model with two complementary modules.

The time-aware module selects the `k_r` most recent neighbors for each node before the query time and learns a score from recent temporal interaction patterns using a small MLP-style model. The official implementation encodes recent interaction time gaps and scores source-destination pairs with an MLP-Mixer plus edge predictor.

The structure-aware module maintains top-`k_s` temporal personalized PageRank scores online. Transitions favor more recent neighbors through an exponential decay factor, and a pair's structural score is the sum of products over shared high-PPR influential nodes.

The hybrid model chooses a validation-tuned scalar weight and combines the time score with the structure score, modulating the time contribution by each endpoint's average recent interaction interval. The central claim is that this explicit combination matches or exceeds stronger temporal GNNs while using much simpler computation.
