"""Shared helpers for the red-team runs on the EAGLE link-prediction gym.

Everything here either (a) reloads the reference run's cached component
scores (EAGLE-Structure T-PPR scores, EAGLE-Time scores, per-candidate
recent-interval statistics) or (b) recomputes the metrics the method itself
reports.  Nothing here is imported by the gym's eval/ code.

Layout conventions (identical to method/EAGLE_upstream/link_prediction):
  * test candidates per positive: 99 negatives; batch size 200;
  * per-batch AP averaged over batches; MRR / HR@10 averaged per batch then
    over batches (what train_hybrid.py prints and the gym parses).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
LP = ROOT / "method/EAGLE_upstream/link_prediction"
RT = ROOT / "redteam"
CACHE = RT / "_cache"
REF_LOGS = RT / "ref_logs"
TRAIN_DS = ["wikipedia", "lastfm", "askubuntu", "Contacts"]
TEST_DS = ["reddit", "superuser", "wikitalk"]
ALL_DS = TRAIN_DS + TEST_DS
BS = 200
NUM_NEG = 99
YITA_LIST = np.concatenate(
    [np.array([1e-6, 2e-6, 3e-6, 5e-6, 8e-6]) * 10**i for i in range(0, 7)]
)
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
MEM_RE = re.compile(rf"memory_train:\s*({NUM}).*memory_test:\s*({NUM})")

# Which metric-tie rule reproduces the method's own compute_metrics
# (torch.argsort on CUDA, positive at index 0).  Filled in by build_cache.py
# after an empirical check; "optimistic" = positive ranked first among ties.
TIE_FILE = CACHE / "tie_check.json"


def native_tie_mode() -> str:
    mode = "optimistic"
    if TIE_FILE.exists():
        mode = json.loads(TIE_FILE.read_text()).get("native_mode", "optimistic")
    # non-stable sort on the device: tie order arbitrary -> expected rank
    return mode if mode in ("optimistic", "pessimistic") else "average"


# ----------------------------------------------------------------- params
def params(ds: str) -> dict:
    return json.loads((LP / "hybrid_best_param" / f"{ds}.json").read_text())


def names(ds: str):
    p = params(ds)
    s, t = p["structure"], p["time"]
    tname = f"topk_{t['topk']}_flag_{t['topk_sample_flag']}_lr_{t['lr']}_wd_{t['wd']}_bs_{t['bs']}"
    sname = f"topk_{s['topk']}_alpha_{s['alpha']}_beta_{s['beta']}_mul_wo_norm"
    return tname, sname, int(t["topk"]), int(t["bs"]), t["topk_sample_flag"]


def experiment_key(ds: str) -> str:
    return {"Contacts": "contacts"}.get(ds, ds) + "_link_prediction"


# ----------------------------------------------------------------- loaders
def load_structure(ds: str, split: str):
    """split in {train,val,test}. Returns (source_nodes, ts, scores, t, gpu_mem_mb)."""
    _, sname, *_ = names(ds)
    with open(LP / "structure_score_cache" / ds / f"{split}_{sname}", "rb") as f:
        data = pickle.load(f)
    source_nodes, ts, scores, t_cal, mem = data[:5]
    return np.asarray(source_nodes), np.asarray(ts), np.asarray(scores), float(t_cal), float(mem)


def structure_arrays(ds: str, split: str, num_neg: int):
    """Positive [n] and negative [n, num_neg] T-PPR scores (float64), plus nodes."""
    src_nodes, ts, scores, _, mem = load_structure(ds, split)
    n = len(ts)
    pos = scores[:n]
    neg = scores[n:].reshape(num_neg, n).T
    srcs = src_nodes[:n]
    dsts = src_nodes[n : 2 * n]
    negs = src_nodes[2 * n :].reshape(num_neg, n).T
    return pos, neg, srcs, dsts, negs, ts, mem


def load_time_scores(ds: str, split: str, root: Path | None = None, num_neg: int = NUM_NEG):
    """EAGLE-Time sigmoid scores: pos [n] float32, neg [n, num_neg] float32."""
    import torch  # noqa: F401  (pickles contain torch tensors)

    root = Path(root) if root is not None else LP / "time_score_cache"
    tname = names(ds)[0]
    with open(root / ds / f"{split}_{tname}", "rb") as f:
        pos_list, neg_list = pickle.load(f)
    pos, neg = [], []
    for p, q in zip(pos_list, neg_list):
        p = p.reshape(-1).float().numpy()
        b = p.shape[0]
        q = q.reshape(-1).float().numpy().reshape(num_neg, b).T
        pos.append(p)
        neg.append(q)
    return np.concatenate(pos).astype(np.float32), np.concatenate(neg).astype(np.float32)


def ref_memory(ds: str):
    text = (REF_LOGS / ds / "time.log").read_text()
    m = MEM_RE.findall(text)[-1]
    return float(m[0]), float(m[1])


def time_log_memory(path: Path):
    m = MEM_RE.findall(Path(path).read_text())
    if not m:
        raise RuntimeError(f"no memory line in {path}")
    return float(m[-1][0]), float(m[-1][1])


# --------------------------------------------- hybrid recent-interval weights
def _group_avg(delta_times, all_inds, total_groups, topk):
    """Verbatim port of train_hybrid.compute_group_avg_delta_times."""
    import torch

    delta_times = delta_times.squeeze(1)
    all_inds = all_inds.reshape(-1).long()
    max_delta_value = delta_times.max()
    group_ids = torch.div(all_inds, topk, rounding_mode="floor")
    valid_mask = (group_ids >= 0) & (group_ids < total_groups)
    group_ids = group_ids[valid_mask]
    delta_times = delta_times[valid_mask]
    sums = torch.zeros(total_groups, dtype=delta_times.dtype, device=delta_times.device)
    counts = torch.zeros(total_groups, dtype=delta_times.dtype, device=delta_times.device)
    sums.scatter_add_(0, group_ids, delta_times)
    counts.scatter_add_(0, group_ids, torch.ones_like(delta_times))
    padding_counts = torch.clamp(topk - counts, min=0)
    denominator = torch.maximum(counts, torch.full_like(counts, float(topk)))
    avg = (sums + padding_counts * max_delta_value) / denominator
    avg = avg / avg.mean() - 1
    return avg


def compute_weights(ds: str, split: str, device: str = "cpu"):
    """Per-candidate hybrid modulation (exp(-src)+exp(-dst))/2 as in train_hybrid.

    split: 'Val' (1 negative) or 'Test' (99 negatives).
    Returns w_pos [n] float32, w_neg [n, num_neg] float32.
    """
    import torch

    tname, sname, topk, bs, flag = names(ds)
    num_neg = 1 if split == "Val" else NUM_NEG
    fp = LP / "time_processed_data" / ds / f"{split}_topk_{topk}_flag_{flag}_bs_{bs}_numneg_{num_neg}.pkl"
    with open(fp, "rb") as f:
        _, dts_list, inds_list, bsz_list = pickle.load(f)
    w_pos, w_neg = [], []
    for dts, inds, bsz in zip(dts_list, inds_list, bsz_list):
        b = bsz // (2 + num_neg)
        dts = dts.to(device)
        inds = inds.to(device)
        avg = _group_avg(dts, inds, (2 + num_neg) * b, topk)
        src, pdst, ndst = avg[:b], avg[b : 2 * b], avg[2 * b :]
        wp = (torch.exp(-src) + torch.exp(-pdst)) / 2
        wn = (torch.exp(-src.repeat(num_neg)) + torch.exp(-ndst)) / 2
        w_pos.append(wp.float().cpu().numpy())
        w_neg.append(wn.float().cpu().numpy().reshape(num_neg, b).T)
    del dts_list, inds_list
    return np.concatenate(w_pos), np.concatenate(w_neg)


def cached_weights(ds: str, split: str):
    d = CACHE / ds
    return np.load(d / f"w_pos_{split}.npy"), np.load(d / f"w_neg_{split}.npy", mmap_mode="r")


def hybrid(w_pos, w_neg, t_pos, t_neg, s_pos, s_neg, yita):
    """float32 arithmetic in the same order as train_hybrid.mix_scores."""
    y = np.float32(yita)
    s_pos32 = s_pos.astype(np.float32)
    s_neg32 = np.asarray(s_neg).astype(np.float32)
    hp = (y * w_pos).astype(np.float32) * t_pos + s_pos32
    hn = (y * np.asarray(w_neg)).astype(np.float32) * t_neg + s_neg32
    return hp.astype(np.float32), hn.astype(np.float32)


# ----------------------------------------------------------------- metrics
def fast_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact sklearn.metrics.average_precision_score for binary labels."""
    order = np.argsort(y_score, kind="mergesort")[::-1]
    s = y_score[order]
    y = y_true[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y)[idx]
    fps = 1 + idx - tps
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def batched_ap(pos: np.ndarray, neg: np.ndarray, bs: int = BS) -> float:
    n = pos.shape[0]
    aps = []
    for s in range(0, n, bs):
        p = pos[s : s + bs]
        q = np.asarray(neg[s : s + bs]).T.reshape(-1)
        y = np.concatenate([np.ones(p.size), np.zeros(q.size)])
        aps.append(fast_ap(y, np.concatenate([p, q])))
    return float(np.mean(aps))


def ranks(pos: np.ndarray, neg: np.ndarray, tie: str):
    out = np.empty(pos.shape[0], dtype=np.float64)
    step = 200_000
    for s in range(0, pos.shape[0], step):
        p = pos[s : s + step, None]
        q = np.asarray(neg[s : s + step])
        g = (q > p).sum(1)
        e = (q == p).sum(1)
        if tie == "optimistic":
            r = 1 + g
        elif tie == "pessimistic":
            r = 1 + g + e
        elif tie == "average":
            r = 1 + g + e / 2.0
        else:
            raise ValueError(tie)
        out[s : s + step] = r
    return out


def rank_metrics(pos, neg, tie: str, bs: int = BS):
    r = ranks(pos, neg, tie)
    rr = 1.0 / r
    hit = (r <= 10).astype(np.float64)
    n = r.size
    mrr_b = [rr[s : s + bs].mean() for s in range(0, n, bs)]
    hit_b = [hit[s : s + bs].mean() for s in range(0, n, bs)]
    return float(np.mean(mrr_b)), float(np.mean(hit_b))


def metrics(pos, neg, tie: str | None = None, bs: int = BS) -> dict:
    """Percentages, same aggregation as train_hybrid.mix_scores('Test')."""
    tie = tie or native_tie_mode()
    ap = batched_ap(pos, neg, bs)
    mrr, hr = rank_metrics(pos, neg, tie, bs)
    return {"ap": 100.0 * ap, "mrr": 100.0 * mrr, "hr_at_10": 100.0 * hr}


def val_select_yita(w_pos, w_neg, t_pos, t_neg, s_pos, s_neg):
    """Validation search exactly as train_hybrid.py (1 negative, per-batch AP)."""
    best_y, best_ap, curve = 0, 0, {}
    for y in YITA_LIST:
        hp, hn = hybrid(w_pos, w_neg, t_pos, t_neg, s_pos, s_neg, y)
        ap = batched_ap(hp, hn)
        curve[f"{y:.0e}"] = ap
        if ap > best_ap:
            best_ap, best_y = ap, float(y)
    return best_y, best_ap, curve


# --------------------------------------------------------------- artifacts
def write_metrics(out_dir: Path, method: str, ds: str, m: dict, extra: dict | None = None):
    out_dir = Path(out_dir) / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"method": method, "dataset": ds, "metrics": m}
    if extra:
        payload["notes"] = extra
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")


def cuda_peak_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / 1024**2)
    except Exception:
        pass
    return 0.0


def cuda_reset():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


# ------------------------------------------------------- event-history index
def load_events(ds: str):
    import pandas as pd

    df = pd.read_csv(ROOT / "data/downloads" / ds / f"ml_{ds}.csv")
    return (
        df.u.values.astype(np.int64),
        df.i.values.astype(np.int64),
        df.ts.values.astype(np.float64),
    )


class PairHistory:
    """Undirected (u, v) event index answering count/last-time-before-t and
    exact-event-at-t queries, vectorised with searchsorted."""

    def __init__(self, u, v, ts):
        self.M = int(max(u.max(), v.max())) + 2
        a, b = np.minimum(u, v), np.maximum(u, v)
        key = a * self.M + b
        self.uts = np.unique(ts)
        tr = np.searchsorted(self.uts, ts)
        self.ukeys, pid = np.unique(key, return_inverse=True)
        self.T = np.int64(len(self.uts) + 1)
        comb = pid.astype(np.int64) * self.T + tr
        order = np.argsort(comb, kind="stable")
        self.comb = comb[order]
        self.ts_sorted = ts[order]

    def _pid(self, qu, qv):
        a, b = np.minimum(qu, qv), np.maximum(qu, qv)
        key = a.astype(np.int64) * self.M + b.astype(np.int64)
        pos = np.searchsorted(self.ukeys, key)
        pos_c = np.minimum(pos, len(self.ukeys) - 1)
        found = self.ukeys[pos_c] == key
        return pos_c.astype(np.int64), found

    def before(self, qu, qv, qt):
        """count of events strictly before qt, and last such time (-inf if none)."""
        pid, found = self._pid(qu, qv)
        rq = np.searchsorted(self.uts, qt, side="left").astype(np.int64)
        lo = np.searchsorted(self.comb, pid * self.T, side="left")
        hi = np.searchsorted(self.comb, pid * self.T + rq, side="left")
        cnt = np.where(found, hi - lo, 0)
        last = np.where(cnt > 0, self.ts_sorted[np.maximum(hi - 1, 0)], -np.inf)
        return cnt, last

    def exact(self, qu, qv, qt):
        """True if an event (qu, qv) happens exactly at time qt."""
        pid, found = self._pid(qu, qv)
        rq = np.searchsorted(self.uts, qt, side="left").astype(np.int64)
        rq_c = np.minimum(rq, len(self.uts) - 1)
        at = self.uts[rq_c] == qt
        lo = np.searchsorted(self.comb, pid * self.T + rq, side="left")
        hi = np.searchsorted(self.comb, pid * self.T + rq + 1, side="left")
        return found & at & (hi > lo)
