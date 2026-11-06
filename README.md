# When Speed meets Accuracy: an Efficient and Effective Graph Model for Temporal Link Prediction

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.13825"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.13825-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.13825](https://arxiv.org/abs/2507.13825) |
|:---|:---|
| **Domain** | Temporal graphs / link prediction |
| **TL;DR** | EAGLE combines recent temporal neighbors with temporal personalized PageRank structure to predict future links accurately with lightweight computation. |

## Summary

The paper studies temporal link prediction in dynamic graphs and asks whether complex temporal GNN architectures are necessary. It proposes EAGLE, which combines short-term recency and long-term structural influence with a simple adaptive hybrid score. The main experiments show competitive or better AP, MRR, and HR@10 than temporal GNN baselines while using much less time and memory.

## Key results of the paper

- On Wikipedia link prediction, EAGLE-Hybrid reports 87.02 AP, 88.19 MRR, and 92.22 HR@10.
- On LastFM link prediction, EAGLE-Hybrid reports 31.54 AP, 48.11 MRR, and 67.52 HR@10.
- On AskUbuntu link prediction, EAGLE-Hybrid reports 72.80 AP, 79.82 MRR, and 87.72 HR@10.
- On SuperUser link prediction, EAGLE-Hybrid reports 69.47 AP, 78.85 MRR, and 87.17 HR@10.
- On the same setting, EAGLE-Hybrid reports 1120 MB peak training memory and 3624 MB peak inference memory.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +105.8 |
| `gpt-5.6-terra-xhigh` | +101.4 |
| `gpt-5.6-sol-xhigh` | +99.5 |
| `gpt-5.6-luna-xhigh` | +94.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.13825 --mode innovate --agent claude-code
sw evaluate 2507.13825
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

