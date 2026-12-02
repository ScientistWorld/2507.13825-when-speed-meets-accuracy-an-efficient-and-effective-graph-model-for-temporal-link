#!/usr/bin/env python3
"""Hand-written streaming baselines for the link-prediction protocol.

    --rule edgebank   memorisation: log(1 + #past events between the pair, either
                      direction), ties broken by how recent the pair's last event is
    --rule recency    the candidate's most recent interaction (any partner)
    --rule combo      edgebank first, candidate recency among unseen pairs

No training; everything comes from the history and the revealed events.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
from stream_client import serve  # noqa: E402


class Heuristic:
    def __init__(self, rule):
        self.rule = rule

    def start(self, info):
        self.M = int(info["max_node_id"]) + 1
        self.cnt = {}
        self.last_pair = {}
        self.last_seen = np.full(self.M, -np.inf)

    def _add(self, s, d, t):
        for k in (s * self.M + d, d * self.M + s) if s != d else (s * self.M + d,):
            self.cnt[k] = self.cnt.get(k, 0) + 1
            self.last_pair[k] = t
        self.last_seen[s] = t
        self.last_seen[d] = t

    def history(self, src, dst, ts, idx):
        for s, d, t in zip(src.tolist(), dst.tolist(), ts.tolist()):
            self._add(s, d, t)

    def observe(self, s, d, t, i):
        self._add(s, d, t)

    def end(self):
        pass

    def score(self, s, t, cand):
        cand = cand.tolist()
        base = s * self.M
        pair = np.zeros(len(cand))
        if self.rule in ("edgebank", "combo"):
            for j, c in enumerate(cand):
                n = self.cnt.get(base + c)
                if n:
                    pair[j] = np.log1p(n) + 0.05 / (1.0 + np.log1p(max(t - self.last_pair[base + c], 0.0) / 60.0))
            if self.rule == "edgebank":
                return pair
        ls = self.last_seen[np.asarray(cand, dtype=np.int64)]
        rec = np.where(np.isfinite(ls), 1.0 / (1.0 + np.log1p(np.maximum(t - ls, 0.0))), 0.0)
        if self.rule == "recency":
            return rec
        return pair + 0.3 * rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["edgebank", "recency", "combo"], required=True)
    serve(Heuristic(ap.parse_args().rule))
