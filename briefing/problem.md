# Problem Definition

The task is transductive temporal link prediction on a continuous-time dynamic graph. The input is a chronologically ordered stream of interactions `(source, destination, timestamp, edge_id, label)`. Given historical interactions before a test timestamp, a method must score the observed positive destination for each source against sampled negative destinations.

The benchmark in this workspace uses seven temporal interaction datasets from the paper's link-prediction experiments: Wikipedia, Reddit, LastFM, AskUbuntu, SuperUser, Contacts, and WikiTalk. Interactions are split chronologically into 70% train, 15% validation, and 15% test. During test evaluation, each positive edge is ranked against 99 sampled negative destinations.

Success means assigning higher scores to future observed links than to negative candidates while keeping memory use low enough to preserve the efficiency side of the benchmark.
