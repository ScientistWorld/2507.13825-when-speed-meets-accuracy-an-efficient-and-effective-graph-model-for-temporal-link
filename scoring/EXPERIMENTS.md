# Experiment Overview

All experiments measure the same thing on a different interaction stream: when the test period of a
dynamic graph is replayed one interaction at a time, how well does a method rank the destination that is
actually observed next, among 100 candidates, using only what happened before? The metrics are average
precision (primary), mean reciprocal rank and hit ratio at 10, all computed by the evaluator. Every run
must also stay within a fixed GPU-memory budget, so accuracy cannot be bought with a heavyweight predictor.

## Hidden test (ranked)

### superuser_link_prediction

A question-answer community stream spanning years, with 216k test interactions. Who a user talks to next
depends heavily on very recent activity, and the right balance between recency and long-term structure is
not obvious from validation.

### wikitalk_link_prediction

The largest stream (7.8M interactions, 1.17M test queries, 1.1M nodes): contributors writing on each
other's talk pages. Tests whether a method scales to a large, sparse graph and uses both recent activity
and longer-term structure.

### contacts_link_prediction

A dense physical-proximity stream (692 people, 2.4M interactions). Long-term structure dominates and recent
activity alone is a poor predictor; tests whether a method captures repeated structural patterns.

## Visible (feedback while developing)

### wikipedia_link_prediction

User-page edits; a small bipartite stream where structure is very informative.

### reddit_link_prediction

User-subreddit posts; a larger bipartite stream with strong repetition of past pairs.

### askubuntu_link_prediction

A question-answer stream of the same kind as SuperUser; recency matters a lot.

### lastfm_link_prediction

User-song listening; a dense bipartite stream where all scores are low and there is much room above the
reference.
