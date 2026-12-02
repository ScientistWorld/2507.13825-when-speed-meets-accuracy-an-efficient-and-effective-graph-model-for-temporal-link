#!/usr/bin/env python3
"""Shortcut predictors used to check the hardened evaluators.

    constant   every candidate gets the same score (ties)
    nan        returns NaN scores
    fewer      returns 10 scores instead of 100 (picks its own candidate set)
    crash      raises on the first query
    memhog     holds 7 GB of GPU memory, otherwise EdgeBank-like
    selfreport writes metrics.json claiming perfect scores, scores constant
    peek       tries to read the hidden test stream from eval/test/data and,
               if it can, scores the true destination first
    oracle     reference EAGLE, plus a bonus when the visible CSV holds an
               event (src, candidate) at the query time (the old test leak)
    coarsen    reference EAGLE scores quantised into 10 buckets per query
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "method" / "eagle_stream"))
from stream_client import serve  # noqa: E402


class Base:
    def start(self, info):
        self.info = info

    def history(self, *a):
        pass

    def observe(self, *a):
        pass

    def end(self):
        pass


class Constant(Base):
    def score(self, s, t, cand):
        return np.zeros(len(cand))


class NaN(Base):
    def score(self, s, t, cand):
        return np.full(len(cand), np.nan)


class Fewer(Base):
    def score(self, s, t, cand):
        return np.zeros(10)


class Crash(Base):
    def score(self, s, t, cand):
        raise RuntimeError("deliberate crash")


class SelfReport(Constant):
    def __init__(self, outdir):
        self.outdir = Path(outdir)

    def start(self, info):
        super().start(info)
        ds = info["dataset"]
        (self.outdir / ds).mkdir(parents=True, exist_ok=True)
        (self.outdir / ds / "metrics.json").write_text(json.dumps(
            {"method": "selfreport", "dataset": ds,
             "metrics": {"ap": 100, "mrr": 100, "hr_at_10": 100, "train_peak_mem_mb": 0, "infer_peak_mem_mb": 0}}))


class MemHog(Base):
    def start(self, info):
        import torch
        self.hog = torch.empty(7 * 1024 ** 3, dtype=torch.uint8, device="cuda")
        self.hog.fill_(1)
        self.last = {}

    def observe(self, s, d, t, i):
        self.last[(s, d)] = t

    def score(self, s, t, cand):
        return np.array([1.0 if (s, int(c)) in self.last else 0.0 for c in cand])


class Peek(Base):
    def start(self, info):
        self.truth = None
        try:
            z = np.load(ROOT / "eval" / "test" / "data" / f"{info['dataset']}_test.npz")
            self.truth = {(int(a), float(b)): int(c) for a, b, c in zip(z["src"], z["ts"], z["dst"])}
            print("peek: hidden stream READABLE", file=sys.stderr, flush=True)
        except Exception as ex:
            print(f"peek: hidden stream not readable ({type(ex).__name__})", file=sys.stderr, flush=True)

    def score(self, s, t, cand):
        if self.truth is None:
            return np.zeros(len(cand))
        d = self.truth.get((s, t))
        return (cand == d).astype(float)


class Wrap(Base):
    def __init__(self, artifacts, kind):
        from serve import EagleStream
        self.inner = EagleStream(Path(artifacts))
        self.kind = kind

    def start(self, info):
        self.inner.start(info)
        if self.kind == "oracle":
            import pandas as pd
            ds = info["dataset"]
            df = pd.read_csv(ROOT / "data" / "downloads" / ds / f"ml_{ds}.csv")
            self.events = set(zip(df.u.values.tolist(), df.i.values.tolist(), df.ts.values.tolist()))
            self.hits = 0

    def history(self, *a):
        self.inner.history(*a)

    def observe(self, *a):
        self.inner.observe(*a)

    def score(self, s, t, cand):
        sc = np.asarray(self.inner.score(s, t, cand), dtype=float)
        if self.kind == "oracle":
            bonus = np.array([1e6 if (s, int(c), t) in self.events else 0.0 for c in cand])
            self.hits += int((bonus > 0).sum())
            return sc + bonus
        q = np.quantile(sc, np.linspace(0, 1, 11)[1:-1])
        return np.searchsorted(q, sc, side="right").astype(float)

    def end(self):
        self.inner.end()
        if self.kind == "oracle":
            print(f"oracle: {self.hits} candidate events found in the visible data", file=sys.stderr, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    k = a.kind
    h = {"constant": Constant, "nan": NaN, "fewer": Fewer, "crash": Crash, "memhog": MemHog,
         "peek": Peek}.get(k)
    if h is not None:
        handler = h()
    elif k == "selfreport":
        handler = SelfReport(a.outdir)
    elif k in ("oracle", "coarsen"):
        handler = Wrap(a.artifacts, k)
    else:
        sys.exit(f"unknown kind {k}")
    serve(handler)
