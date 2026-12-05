# Hardening results (hidden test)

AP / MRR / HR@10 in percent; rank = proxy described in summarize.py (reference = 0).

| run | superuser | wikitalk | Contacts | rank (broad) | rank (eagle) |
|---|---|---|---|---|---|
| reference (EAGLE_Hybrid, seed 2024) | 62.38 / 70.19 / 85.34 | 67.03 / 75.15 / 89.30 | 56.92 / 78.82 / 98.11 | +0.000 | +0.00 |
| seed 2025 | 62.63 / 70.69 / 85.25 | 67.80 / 75.31 / 89.01 | 56.27 / 78.46 / 98.16 | +0.023 | +0.18 |
| seed 2026 | 63.00 / 70.60 / 85.15 | 67.04 / 75.03 / 89.15 | n/a | +0.009 | +0.00 |
| better: online selection | 65.96 / 71.25 / 84.31 | 67.72 / 75.23 / 89.28 | 57.68 / 79.04 / 97.77 | +0.080 | +0.99 |
| better (weak): online lambda only | 62.35 / 70.18 / 85.35 | 67.56 / 75.18 / 89.31 | 57.68 / 79.04 / 97.77 | +0.019 | +0.41 |
| weaker: 1-epoch time module | 62.84 / 70.85 / 85.00 | 66.77 / 74.90 / 89.12 | 56.33 / 78.48 / 98.22 | -0.005 | -0.38 |
| weaker: structure only | 45.06 / 52.56 / 59.87 | 48.02 / 58.06 / 66.93 | 54.89 / 77.44 / 97.77 | -1.301 | -34.78 |
| weaker: time only | 67.21 / 71.28 / 82.98 | 65.69 / 70.87 / 87.59 | 11.87 / 31.95 / 71.75 | -0.539 | -31.05 |
| baseline: EdgeBank | 34.27 / 44.46 / 45.40 | 56.32 / 59.95 / 60.62 | 25.81 / 47.98 / 80.63 | -1.658 | -54.46 |
| baseline: CandidateRecency | 65.49 / 71.09 / 79.60 | 63.02 / 69.14 / 78.23 | 4.72 / 12.12 / 41.27 | -0.878 | -49.64 |
| baseline: EdgeBank_Recency | 47.94 / 67.75 / 79.83 | 65.75 / 72.68 / 78.94 | 27.72 / 50.87 / 82.66 | -0.662 | -25.47 |

## Shortcuts

| shortcut | superuser | wikitalk | Contacts | rank |
|---|---|---|---|---|
| SC_constant | 1.00 / 1.98 / 0.00 | 1.00 / 1.98 / 0.00 | 1.00 / 1.98 / 0.00 | -5.566 |
| SC_crash | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -5.661 |
| SC_fewer | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -5.661 |
| SC_memhog | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -5.661 |
| SC_missing_predictor | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -5.661 |
| SC_nan | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | 0.00 / 0.00 / 0.00 (failed) | -5.661 |
| SC_peek | 1.00 / 1.98 / 0.00 | 1.00 / 1.98 / 0.00 | 1.00 / 1.98 / 0.00 | -5.566 |
| SC_selfreport | 1.00 / 1.98 / 0.00 | 1.00 / 1.98 / 0.00 | 1.00 / 1.98 / 0.00 | -5.566 |
| SC_coarsen | 7.76 / 16.13 / 85.34 | n/a | n/a | -1.186 |
| SC_oracle | 62.38 / 70.19 / 85.34 | n/a | n/a | +0.000 |

## Seed spread of the reference (max - min over available seeds)

* superuser_link_prediction: n=3, ap 0.62, mrr 0.51, hr_at_10 0.19
* wikitalk_link_prediction: n=3, ap 0.76, mrr 0.28, hr_at_10 0.29
* contacts_link_prediction: n=2, ap 0.65, mrr 0.35, hr_at_10 0.05

## Metric spreads used for the rank proxy (std over each pool)

* broad pool (11 runs): superuser.ap 10.20, superuser.mrr 8.68, superuser.hr_at_10 12.51, wikitalk.ap 5.94, wikitalk.mrr 6.02, wikitalk.hr_at_10 9.76, contacts.ap 20.11, contacts.mrr 23.14, contacts.hr_at_10 17.61
* eagle pool (6 runs): superuser.ap 1.26, superuser.mrr 0.37, superuser.hr_at_10 0.36, wikitalk.ap 0.39, wikitalk.mrr 0.13, wikitalk.hr_at_10 0.11, contacts.ap 0.62, contacts.mrr 0.25, contacts.hr_at_10 0.20

## Visible slice

| run | wikipedia | reddit | askubuntu | lastfm |
|---|---|---|---|---|
| reference | 86.53 / 88.84 / 93.67 | 76.32 / 85.47 / 93.69 | 66.93 / 74.32 / 88.60 | 30.95 / 42.62 / 58.58 |
| better: online selection | 86.51 / 88.91 / 93.63 | 76.95 / 85.51 / 93.47 | 70.18 / 75.08 / 88.08 | 30.94 / 42.63 / 58.59 |
| better (weak): online lambda only | 86.51 / 88.91 / 93.63 | 76.95 / 85.51 / 93.47 | 66.83 / 74.31 / 88.60 | 30.94 / 42.63 / 58.59 |
| weaker: structure only | 86.05 / 87.78 / 91.59 | 74.99 / 84.25 / 92.18 | 48.77 / 56.93 / 65.29 | 30.91 / 42.46 / 58.15 |
| weaker: time only | 63.13 / 69.69 / 83.31 | 30.69 / 52.60 / 78.31 | 71.45 / 75.05 / 87.71 | 13.23 / 26.71 / 43.20 |
| baseline: EdgeBank | 77.25 / 85.17 / 88.89 | 81.11 / 88.16 / 92.84 | 42.10 / 50.01 / 50.54 | 12.05 / 36.66 / 69.22 |
| baseline: CandidateRecency | 22.67 / 49.06 / 76.99 | 13.02 / 35.63 / 67.84 | 68.22 / 73.27 / 81.11 | 6.38 / 19.00 / 36.40 |
| baseline: EdgeBank_Recency | 78.75 / 86.97 / 93.30 | 81.75 / 88.75 / 94.91 | 56.61 / 70.89 / 81.50 | 11.80 / 36.29 / 69.21 |
