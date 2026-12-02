"""Append-only store of each node's interaction times (numba).

Equivalent to the official NeighborFinder.find_before + 'last' selection used
by EAGLE-Time: for a query at time t, a node's k most recent interactions
strictly before t (both endpoints of every event count), most recent first.
Events arrive in chronological order, so each node keeps a backward-linked
list of its occurrences.
"""

from __future__ import annotations

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _append(occ_time, occ_prev, last_occ, n_occ, src, dst, ts):
    for e in range(len(src)):
        for node in (src[e], dst[e]):
            occ_time[n_occ] = ts[e]
            occ_prev[n_occ] = last_occ[node]
            last_occ[node] = n_occ
            n_occ += 1
    return n_occ


@nb.njit(cache=True)
def _recent(occ_time, occ_prev, last_occ, nodes, t, topk, out_dt, out_cnt):
    for i in range(len(nodes)):
        j = last_occ[nodes[i]]
        while j >= 0 and occ_time[j] >= t:
            j = occ_prev[j]
        c = 0
        while j >= 0 and c < topk:
            out_dt[i, c] = t - occ_time[j]
            c += 1
            j = occ_prev[j]
        for k in range(c, topk):
            out_dt[i, k] = 0.0
        out_cnt[i] = c


class RecentTimes:
    def __init__(self, num_nodes: int, capacity: int = 1 << 20):
        self.last_occ = np.full(num_nodes, -1, dtype=np.int64)
        self.occ_time = np.zeros(capacity, dtype=np.float64)
        self.occ_prev = np.zeros(capacity, dtype=np.int64)
        self.n = 0

    def _reserve(self, extra: int):
        need = self.n + extra
        if need <= len(self.occ_time):
            return
        cap = max(need, 2 * len(self.occ_time))
        self.occ_time = np.concatenate([self.occ_time, np.zeros(cap - len(self.occ_time))])
        self.occ_prev = np.concatenate([self.occ_prev, np.zeros(cap - len(self.occ_prev), dtype=np.int64)])

    def add(self, src, dst, ts):
        src = np.ascontiguousarray(src, dtype=np.int64)
        dst = np.ascontiguousarray(dst, dtype=np.int64)
        ts = np.ascontiguousarray(ts, dtype=np.float64)
        self._reserve(2 * len(src))
        self.n = _append(self.occ_time, self.occ_prev, self.last_occ, self.n, src, dst, ts)

    def recent(self, nodes, t, topk):
        nodes = np.ascontiguousarray(nodes, dtype=np.int64)
        out_dt = np.empty((len(nodes), topk), dtype=np.float64)
        out_cnt = np.empty(len(nodes), dtype=np.int64)
        _recent(self.occ_time, self.occ_prev, self.last_occ, nodes, float(t), topk, out_dt, out_cnt)
        return out_dt, out_cnt
