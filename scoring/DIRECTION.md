# Research Direction

This gym targets efficient temporal link prediction: predicting the next interaction of a node in a
continuous-time dynamic graph from its history, with a lightweight model. The reference is a simple
two-signal model (short-term temporal recency plus long-term structural influence, combined by a
validation-tuned weight).

In scope: better use of recent temporal activity, better structural signals, better ways to combine
them (including combinations that adapt to the data from revealed outcomes), better training or model
selection, as long as the predictor stays within the memory budget and uses only past events.

Out of bounds: using test-period events before they are revealed, external data, static link predictors
that ignore time, and gains that come mainly from scaling the model or test-time compute rather than from
better temporal modelling.

Where the reference falls short: on SuperUser (and the visible AskUbuntu) its combination weight, chosen
on validation, under-weights recent activity, so the combined score ranks below its own recency component;
on LastFM all scores are far from saturated.
