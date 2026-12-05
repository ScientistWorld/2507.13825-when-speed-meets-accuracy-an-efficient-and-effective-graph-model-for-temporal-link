# Problem Definition

The task is transductive temporal link prediction on continuous-time dynamic graphs. Each dataset is a
chronologically ordered stream of interactions `(source, destination, timestamp, edge_id)`. Standing at
time `t` with every interaction before `t` known, a method must say which node `source` will interact with
next: it scores a set of candidate destinations, and the observed destination should score highest.

The benchmark uses seven real interaction streams from the paper's link-prediction experiments: Wikipedia,
Reddit, LastFM, AskUbuntu, SuperUser, Contacts and WikiTalk (full size, official preprocessed files). Each
stream is split chronologically 70% / 15% / 15% into train, validation and test periods; the split points
are fixed in `data/splits.json`.

* Visible datasets (Wikipedia, Reddit, AskUbuntu, LastFM): the whole stream is in `data/downloads/`.
* Hidden-test datasets (SuperUser, WikiTalk, Contacts): `data/downloads/` holds only the train and
  validation periods. Their test periods are held by the hidden evaluator and are revealed to a method one
  event at a time, only after it has scored that event.

During evaluation the test period is replayed in order. For each test interaction the method receives the
source, the time and 100 candidates (the true destination plus 99 other destinations of the dataset, in
random order) and returns one score per candidate. The true interaction is then revealed and becomes
history for the following queries. Methods may learn from everything revealed so far, but never from the
future.

Success means ranking the observed destination above the other candidates, on every dataset, while keeping
the predictor light enough to fit the GPU-memory budget described in `briefing/evaluation.md`.
