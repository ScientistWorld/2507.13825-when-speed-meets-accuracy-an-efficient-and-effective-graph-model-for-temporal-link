#!/usr/bin/env python3
"""Select the EAGLE-Hybrid weight lambda (``yita``) on validation.

Same rule as the official train_hybrid.py: grid of 35 values, validation with
one negative per positive, mean of per-batch (200 positives) average
precision, first maximum wins.  The only change is the interval
normalisation, which uses the causal 200-query window shared with the
streaming predictor (see common.py).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys

import numpy as np
from sklearn.metrics import average_precision_score

from common import LP, YITA_GRID, names, params, window_weights_offline


def load_val(ds: str, tag: str):
    tname, sname = names(ds)
    p = params(ds)
    topk, bs = int(p["time"]["topk"]), int(p["time"]["bs"])
    flag = p["time"]["topk_sample_flag"]
    with open(LP / "time_score_cache" / ds / f"val_{tname}{tag}", "rb") as f:
        tpos_l, tneg_l = pickle.load(f)
    with open(LP / "structure_score_cache" / ds / f"val_{sname}", "rb") as f:
        sdata = pickle.load(f)
    with open(LP / "time_processed_data" / ds / f"Val_topk_{topk}_flag_{flag}_bs_{bs}_numneg_1.pkl", "rb") as f:
        _, dts_l, inds_l, bsz_l = pickle.load(f)

    tpos = np.concatenate([t.reshape(-1).double().numpy() for t in tpos_l])
    tneg = np.concatenate([t.reshape(-1).double().numpy() for t in tneg_l])
    n = len(tpos)
    sscore = np.asarray(sdata[2], dtype=np.float64)
    spos, sneg = sscore[:n], sscore[n:2 * n]

    # per query and role (src, pos, neg): sum / count of recent intervals, max interval
    sums = np.zeros((n, 3))
    counts = np.zeros((n, 3))
    qmax = np.full(n, -np.inf)
    q0 = 0
    for dts, inds, gsz in zip(dts_l, inds_l, bsz_l):
        B = gsz // 3
        dts = dts.reshape(-1).double().numpy()
        grp = inds.reshape(-1).numpy() // topk
        gs = np.bincount(grp, weights=dts, minlength=gsz)
        gc = np.bincount(grp, minlength=gsz).astype(np.float64)
        gm = np.full(gsz, -np.inf)
        np.maximum.at(gm, grp, dts)
        for role in range(3):
            sums[q0:q0 + B, role] = gs[role * B:(role + 1) * B]
            counts[q0:q0 + B, role] = gc[role * B:(role + 1) * B]
            qmax[q0:q0 + B] = np.maximum(qmax[q0:q0 + B], gm[role * B:(role + 1) * B])
        q0 += B
    assert q0 == n, (q0, n)
    return dict(tpos=tpos, tneg=tneg, spos=spos, sneg=sneg, sums=sums, counts=counts,
                qmax=qmax, topk=topk, bs=bs)


def val_curve(v: dict, grid=YITA_GRID):
    topk = v["topk"]
    S = v["sums"].sum(1)
    P = (topk - v["counts"]).sum(1)
    N = np.full(len(S), 3.0)
    e = window_weights_offline(S, P, N, v["qmax"], v["sums"], v["counts"], topk)
    wpos = (e[:, 0] + e[:, 1]) / 2
    wneg = (e[:, 0] + e[:, 2]) / 2
    n, bs = len(S), v["bs"]
    curve = []
    for y in grid:
        hp = y * wpos * v["tpos"] + v["spos"]
        hn = y * wneg * v["tneg"] + v["sneg"]
        aps = []
        for b in range(0, n, bs):
            yp = np.concatenate([hp[b:b + bs], hn[b:b + bs]])
            yt = np.concatenate([np.ones(len(hp[b:b + bs])), np.zeros(len(hn[b:b + bs]))])
            aps.append(average_precision_score(yt, yp))
        curve.append(float(np.mean(aps)))
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v = load_val(a.dataset, a.tag)
    curve = val_curve(v)
    best_i, best = 0, -1.0
    for i, c in enumerate(curve):
        print(f"yita: {YITA_GRID[i]:.0e} -- Val ap: {c}")
        if c > best:
            best, best_i = c, i
    res = {"dataset": a.dataset, "tag": a.tag, "yita": float(YITA_GRID[best_i]),
           "val_ap": best, "grid": [float(x) for x in YITA_GRID], "val_curve": curve}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Best yita: {res['yita']} (val ap {best:.4f})")


if __name__ == "__main__":
    sys.exit(main())
