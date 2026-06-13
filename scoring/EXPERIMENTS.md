# Experiment Overview

## wikipedia_link_prediction

Tests whether a method ranks future observed Wikipedia interactions above sampled negative destinations under the paper's main chronological link-prediction protocol. It also records peak memory usage during training and inference so the accuracy result cannot be improved by ignoring the efficiency side of the claim.

## reddit_link_prediction

Tests whether a method ranks future observed Reddit interactions above sampled negative destinations under the same chronological link-prediction protocol. This adds a larger and more active interaction graph, so a method must generalize beyond the single Wikipedia setting.

## lastfm_link_prediction

Tests whether a method ranks future user-song interactions in LastFM above sampled negative destinations under the paper's chronological protocol. This dataset stresses a bipartite recommendation-style graph where the paper reports a large gain from structural influence.

## askubuntu_link_prediction

Tests whether a method ranks future AskUbuntu interactions above sampled negative destinations under the paper's chronological protocol. This dataset stresses a question-answer community graph where recent interaction patterns are especially important in the paper's reported results.

## superuser_link_prediction

Tests whether a method ranks future SuperUser interactions above sampled negative destinations under the paper's chronological protocol. This dataset adds another question-answer community graph with different scale and temporal dynamics from AskUbuntu.

## contacts_link_prediction

Tests whether a method ranks future physical-proximity Contacts interactions above sampled negative destinations under the paper's chronological protocol. It also records memory usage, since this is one of the datasets where the paper reports full efficiency constraints.

## wikitalk_link_prediction

Tests whether a method ranks future WikiTalk page-edit interactions above sampled negative destinations under the paper's chronological protocol. It also records memory usage, since this is the largest graph in the paper and one of the reported scalability settings.
