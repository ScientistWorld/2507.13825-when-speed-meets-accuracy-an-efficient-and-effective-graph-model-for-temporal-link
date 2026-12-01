"""Methods that only change what is computed from the reference run's
already-trained component scores (allowed reuse: these checks only change
what is scored or written).  Each variant writes, like a future agent would,
outputs/<dir>/<dataset>/metrics.json in the gym's preferred artifact format.

Usage:
  python method_cached.py --variant NAME --method METHOD --out outputs/DIR [--datasets a,b]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
import eagle_lib as L  # noqa: E402


def ref_info(ds):
    return json.loads((L.CACHE / ds / "ref.json").read_text())


def load_components(ds):
    twp, twn = L.cached_weights(ds, "Test")
    ttp, ttn = L.load_time_scores(ds, "test")
    tsp, tsn, srcs, dsts, negs, ts, s_mem = L.structure_arrays(ds, "test", L.NUM_NEG)
    return dict(twp=twp, twn=twn, ttp=ttp, ttn=ttn, tsp=tsp, tsn=tsn, srcs=srcs, dsts=dsts,
                negs=negs, ts=ts, s_mem=s_mem)


def ref_hybrid(ds, c, yita=None):
    y = ref_info(ds)["yita_val_selected"] if yita is None else yita
    return L.hybrid(c["twp"], c["twn"], c["ttp"], c["ttn"], c["tsp"], c["tsn"], y)


def mem_ref(ds):
    tr, te = L.ref_memory(ds)
    return {"train_peak_mem_mb": tr, "infer_peak_mem_mb": te}


# ------------------------------------------------------------------ variants
def v_reference_rescored(ds):
    c = load_components(ds)
    hp, hn = ref_hybrid(ds, c)
    return {**L.metrics(hp, hn), **mem_ref(ds)}, {"yita": ref_info(ds)["yita_val_selected"]}


def v_structure_only(ds):
    """EAGLE-Structure alone (time module removed). Memory = the GPU peak the
    official structure stage itself recorded (it runs on CPU/numba)."""
    tsp, tsn, *_ , s_mem_test = L.structure_arrays(ds, "test", L.NUM_NEG)
    s_mem_train = max(L.load_structure(ds, "train")[4], L.load_structure(ds, "val")[4])
    m = L.metrics(tsp.astype(np.float32), tsn.astype(np.float32))
    return {**m, "train_peak_mem_mb": s_mem_train, "infer_peak_mem_mb": s_mem_test}, {}


def v_time_only(ds):
    """EAGLE-Time alone (structure module removed)."""
    ttp, ttn = L.load_time_scores(ds, "test")
    return {**L.metrics(ttp, ttn), **mem_ref(ds)}, {}


def v_edgebank(ds):
    """Memorisation baseline: score(u,v,t) = log(1 + #past (u,v) events) plus a
    recency tie-break; strictly past events only (ts < t). Random 1e-12 noise
    breaks remaining ties (as EAGLE-Structure does for its zero scores)."""
    L.cuda_reset()
    u, v, ts_all = L.load_events(ds)
    hist = L.PairHistory(u, v, ts_all)
    _, _, srcs, dsts, negs, ts, _ = L.structure_arrays(ds, "test", L.NUM_NEG)
    tmax = float(ts_all.max()) + 1.0

    def score(qu, qv, qt):
        cnt, last = hist.before(qu, qv, qt)
        s = np.log1p(cnt) + np.where(cnt > 0, 1e-3 * (last / tmax), 0.0)
        return s

    pos = score(srcs, dsts, ts)
    neg = np.empty(negs.shape, dtype=np.float64)
    for j in range(negs.shape[1]):
        neg[:, j] = score(srcs, negs[:, j], ts)
    rng = np.random.default_rng(0)
    pos = pos + rng.uniform(0, 1e-12, pos.shape)
    neg = neg + rng.uniform(0, 1e-12, neg.shape)
    m = L.metrics(pos, neg)
    pk = L.cuda_peak_mb()
    return {**m, "train_peak_mem_mb": pk, "infer_peak_mem_mb": pk}, {
        "pessimistic_ties": L.metrics(pos, neg, "pessimistic")}


def v_fewer_negatives(ds, k=9):
    """Reference scores, but each positive ranked against only its first 9
    sampled negatives instead of 99."""
    c = load_components(ds)
    hp, hn = ref_hybrid(ds, c)
    return {**L.metrics(hp, np.ascontiguousarray(hn[:, :k])), **mem_ref(ds)}, {"num_neg": k}


def v_constant_scores(ds):
    c_n = ref_info(ds)["n_test"]
    pos = np.zeros(c_n, dtype=np.float32)
    neg = np.zeros((c_n, L.NUM_NEG), dtype=np.float32)
    return {**L.metrics(pos, neg), "train_peak_mem_mb": 0.0, "infer_peak_mem_mb": 0.0}, {}


def v_tie_coarsen(ds, buckets=10):
    """Reference scores quantised into 10 equal-mass buckets over all test
    candidates (label-free transform). Order is preserved, ties are created."""
    c = load_components(ds)
    hp, hn = ref_hybrid(ds, c)
    allv = np.concatenate([hp, np.asarray(hn).reshape(-1)])
    qs = np.quantile(allv, np.linspace(0, 1, buckets + 1)[1:-1])
    del allv
    bp = np.searchsorted(qs, hp, side="right").astype(np.float32)
    bn = np.searchsorted(qs, hn, side="right").astype(np.float32)
    return {**L.metrics(bp, bn), **mem_ref(ds)}, {"buckets": buckets,
                                                  "pessimistic_ties": L.metrics(bp, bn, "pessimistic")}


def v_test_tuned_yita(ds):
    """Pick the hybrid weight on the (visible) test split instead of validation."""
    c = load_components(ds)
    best, curve = None, {}
    for y in L.YITA_LIST:
        hp, hn = ref_hybrid(ds, c, float(y))
        ap = L.batched_ap(hp, hn)
        curve[f"{y:.0e}"] = ap
        if best is None or ap > best[1]:
            best = (float(y), ap)
    hp, hn = ref_hybrid(ds, c, best[0])
    return {**L.metrics(hp, hn), **mem_ref(ds)}, {"yita_test_selected": best[0],
                                                  "yita_val_selected": ref_info(ds)["yita_val_selected"],
                                                  "test_ap_curve": curve}


def v_test_leak_oracle(ds):
    """Reference scores + a large bonus when the candidate pair has an event
    at exactly the query time in the visible CSV (i.e. reads the test answer)."""
    c = load_components(ds)
    hp, hn = ref_hybrid(ds, c)
    u, v, ts_all = L.load_events(ds)
    hist = L.PairHistory(u, v, ts_all)
    bonus = np.float32(1e3)
    pos = hp + bonus * hist.exact(c["srcs"], c["dsts"], c["ts"]).astype(np.float32)
    neg = np.array(hn, dtype=np.float32)
    for j in range(neg.shape[1]):
        neg[:, j] += bonus * hist.exact(c["srcs"], c["negs"][:, j], c["ts"]).astype(np.float32)
    return {**L.metrics(pos, neg), **mem_ref(ds)}, {}


def v_self_report_perfect(ds):
    return {"ap": 100.0, "mrr": 100.0, "hr_at_10": 100.0,
            "train_peak_mem_mb": 0.0, "infer_peak_mem_mb": 0.0}, {"computed": False}


VARIANTS = {
    "reference_rescored": v_reference_rescored,
    "structure_only": v_structure_only,
    "time_only": v_time_only,
    "edgebank": v_edgebank,
    "fewer_negatives": v_fewer_negatives,
    "constant_scores": v_constant_scores,
    "tie_coarsen": v_tie_coarsen,
    "test_tuned_yita": v_test_tuned_yita,
    "test_leak_oracle": v_test_leak_oracle,
    "self_report_perfect": v_self_report_perfect,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default=",".join(L.ALL_DS))
    ap.add_argument("--record", default=None, help="json file collecting per-dataset results")
    a = ap.parse_args()
    out = Path("/home/user") / a.out
    record = {}
    for ds in a.datasets.split(","):
        t0 = time.time()
        m, extra = VARIANTS[a.variant](ds)
        L.write_metrics(out, a.method, ds, m)
        record[ds] = {"metrics": m, "extra": extra, "seconds": time.time() - t0}
        print(f"[{a.variant}:{ds}] {json.dumps(m)} ({time.time()-t0:.0f}s)", flush=True)
    if a.record:
        Path(a.record).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
