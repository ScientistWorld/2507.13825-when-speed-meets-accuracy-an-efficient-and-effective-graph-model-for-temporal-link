# Overview

- **Paper ID:** 2507.13825
- **Title:** When Speed meets Accuracy: an Efficient and Effective Graph Model for Temporal Link Prediction
- **Domain:** Temporal graphs / link prediction
- **TL;DR:** EAGLE combines recent temporal neighbors with temporal personalized PageRank structure to predict future links accurately with lightweight computation.

## Short Summary

The paper studies temporal link prediction in dynamic graphs and asks whether complex temporal GNN architectures are necessary. It proposes EAGLE, which combines short-term recency and long-term structural influence with a simple adaptive hybrid score. The main experiments show competitive or better AP, MRR, and HR@10 than temporal GNN baselines while using much less time and memory.

## Key Results

- On Wikipedia link prediction, EAGLE-Hybrid reports 87.02 AP, 88.19 MRR, and 92.22 HR@10.
- On LastFM link prediction, EAGLE-Hybrid reports 31.54 AP, 48.11 MRR, and 67.52 HR@10.
- On AskUbuntu link prediction, EAGLE-Hybrid reports 72.80 AP, 79.82 MRR, and 87.72 HR@10.
- On SuperUser link prediction, EAGLE-Hybrid reports 69.47 AP, 78.85 MRR, and 87.17 HR@10.
- On Wikipedia, EAGLE-Hybrid reports 1120 MB peak training memory and 3624 MB peak inference memory; on WikiTalk 5129 / 6067 MB (Table 4).
- On WikiTalk and Contacts EAGLE-Hybrid reports 67.34 and 54.24 AP, above TGAT and Zebra (Table 3).

In this gym SuperUser, WikiTalk and Contacts form the hidden test; Wikipedia, Reddit, AskUbuntu and LastFM are visible.
