# Experiment Overview

## wikipedia_link_prediction

Tests whether a method ranks future observed Wikipedia interactions above sampled negative destinations under the chronological link-prediction protocol. It also records peak memory usage during training and inference so the accuracy result cannot be improved by ignoring the efficiency side of the benchmark.

## reddit_link_prediction

Tests whether a method ranks future observed Reddit interactions above sampled negative destinations under the same chronological link-prediction protocol. This adds a larger and more active interaction graph, so a method must generalize beyond the single Wikipedia setting.

## lastfm_link_prediction

Tests whether a method ranks future user-song interactions in LastFM above sampled negative destinations under the chronological protocol. This dataset stresses a bipartite recommendation-style graph with different score ranges from the social-interaction datasets.

## askubuntu_link_prediction

Tests whether a method ranks future AskUbuntu interactions above sampled negative destinations under the chronological protocol. This dataset stresses a question-answer community graph with dense repeated interactions.

## superuser_link_prediction

Tests whether a method ranks future SuperUser interactions above sampled negative destinations under the chronological protocol. This dataset adds another question-answer community graph with different scale and temporal dynamics from AskUbuntu.

## contacts_link_prediction

Tests whether a method ranks future physical-proximity Contacts interactions above sampled negative destinations under the chronological protocol. It also records memory usage, since this is one of the datasets where full efficiency constraints are part of the benchmark.

## wikitalk_link_prediction

Tests whether a method ranks future WikiTalk page-edit interactions above sampled negative destinations under the chronological protocol. It also records memory usage, since this is the largest graph in the benchmark and a scalability setting.
