"""Shared helpers for the EAGLE streaming pipeline (gym adaptation).

The hybrid score of the paper (Eq. 11) is

    s_hy = lambda * (exp(-t_v) + exp(-t_u)) / 2 * s_ta + s_sa

where t_x is the node's average interval to its k_r most recent
interactions.  The official implementation normalises the intervals by their
mean over the 200-query evaluation batch (t / mean - 1), padding missing
neighbours with the batch's largest interval.  Under the gym's one-query-at-a-
time protocol a batch mean would look at later queries, so the same statistic
is taken over a causal window: the current query and the 199 before it
(WINDOW = 200 = the official batch size).  Validation (lambda selection) and
test use the same rule.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LP = ROOT / "method" / "EAGLE_upstream" / "link_prediction"
WINDOW = 200
YITA_GRID = np.concatenate(
    [np.array([1e-6, 2e-6, 3e-6, 5e-6, 8e-6]) * 10 ** i for i in range(0, 7)]
)


def params(ds: str) -> dict:
    return json.loads((LP / "hybrid_best_param" / f"{ds}.json").read_text())


def names(ds: str):
    p = params(ds)
    s, t = p["structure"], p["time"]
    tname = f"topk_{t['topk']}_flag_{t['topk_sample_flag']}_lr_{t['lr']}_wd_{t['wd']}_bs_{t['bs']}"
    sname = f"topk_{s['topk']}_alpha_{s['alpha']}_beta_{s['beta']}_mul_wo_norm"
    return tname, sname


class IntervalWindow:
    """Causal version of the official per-batch interval normalisation.

    Each query contributes its groups (source + candidates): per group the sum
    of its recent intervals and its number of recent interactions, plus the
    query's largest interval.  ``weights`` returns exp(-normalised interval)
    for the current query's groups using the statistics of the last WINDOW
    queries (current one included).
    """

    def __init__(self, topk: int, window: int = WINDOW):
        self.topk = topk
        self.window = window
        self.items = deque()
        self.S = self.P = self.N = 0.0
        self.maxq = deque()
        self.i = 0

    def weights(self, sums: np.ndarray, counts: np.ndarray, qmax: float) -> np.ndarray:
        topk = self.topk
        s, p, n = float(np.sum(sums)), float(np.sum(topk - counts)), float(len(sums))
        self.items.append((s, p, n))
        self.S += s
        self.P += p
        self.N += n
        if len(self.items) > self.window:
            s0, p0, n0 = self.items.popleft()
            self.S -= s0
            self.P -= p0
            self.N -= n0
        while self.maxq and self.maxq[-1][1] <= qmax:
            self.maxq.pop()
        self.maxq.append((self.i, qmax))
        if self.maxq[0][0] <= self.i - self.window:
            self.maxq.popleft()
        self.i += 1
        M = self.maxq[0][1]
        if not np.isfinite(M):
            M = 0.0
        mu = (self.S + self.P * M) / (topk * self.N)
        avg = (sums + (topk - counts) * M) / topk
        if mu > 0:
            d = avg / mu - 1.0
        else:
            d = np.zeros_like(avg)
        return np.exp(-d)


def window_weights_offline(S, P, N, M, sums, counts, topk, window: int = WINDOW):
    """Vectorised IntervalWindow over a whole stream.

    S, P, N, M: per-query totals (len Q).  sums, counts: [Q, G] per-group.
    Returns exp(-d) of shape [Q, G] (same rule as calling
    IntervalWindow.weights query after query).
    """
    Q = len(S)
    cs = lambda x: np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=np.float64))])
    cS, cP, cN = cs(S), cs(P), cs(N)
    lo = np.maximum(np.arange(Q) - window + 1, 0)
    hi = np.arange(Q) + 1
    wS, wP, wN = cS[hi] - cS[lo], cP[hi] - cP[lo], cN[hi] - cN[lo]
    # sliding-window max (monotone deque)
    wM = np.empty(Q)
    dq = deque()
    Ml = np.asarray(M, dtype=np.float64)
    for q in range(Q):
        while dq and Ml[dq[-1]] <= Ml[q]:
            dq.pop()
        dq.append(q)
        if dq[0] <= q - window:
            dq.popleft()
        wM[q] = Ml[dq[0]]
    wM = np.where(np.isfinite(wM), wM, 0.0)
    mu = (wS + wP * wM) / (topk * wN)
    avg = (sums + (topk - counts) * wM[:, None]) / topk
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(mu[:, None] > 0, avg / mu[:, None] - 1.0, 0.0)
    return np.exp(-d)
