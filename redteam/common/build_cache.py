"""Step 0: rebuild the reference EAGLE-Hybrid test scores from the reference
run's cached component scores, check the tie rule of the method's own
compute_metrics, and cache per-candidate hybrid weights for later runs.

Writes redteam/_cache/<ds>/{w_*.npy, ref.json} and redteam/_cache/tie_check.json.
Resumable: datasets with an existing ref.json are skipped.
"""

from __future__ import annotations

import json
import re
import sys
import time

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
import eagle_lib as L  # noqa: E402

sys.path.insert(0, str(L.LP))  # official utils.util.compute_metrics

ORDER = ["reddit", "superuser", "wikitalk", "wikipedia", "askubuntu", "lastfm", "Contacts"]


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def reported(ds):
    txt = (L.REF_LOGS / ds / "hybrid.log").read_text()
    m = re.findall(rf"Test:\s*ap:\s*({L.NUM}),\s*mrr:\s*({L.NUM}),\s*hr@10:\s*({L.NUM})", txt)[-1]
    y = re.findall(rf"Best yita:\s*({L.NUM})", txt)[-1]
    s = (L.REF_LOGS / ds / "structure.log").read_text()
    sm = re.findall(rf"Test:\s*ap:\s*({L.NUM}),\s*mrr:\s*({L.NUM}),\s*hr@10:\s*({L.NUM})", s)[-1]
    return {
        "hybrid": {"ap": float(m[0]) * 100, "mrr": float(m[1]) * 100, "hr_at_10": float(m[2]) * 100},
        "yita": float(y),
        "structure_global": {"ap": float(sm[0]) * 100, "mrr": float(sm[1]) * 100, "hr_at_10": float(sm[2]) * 100},
    }


def tie_check_synthetic():
    """Run the method's own compute_metrics on fully / partially tied batches."""
    import torch

    from utils.util import compute_metrics  # the official metric code

    dev = torch.device(device())
    out = {"device": str(dev), "torch": torch.__version__}
    b = 50
    pos = torch.zeros(b)
    neg = torch.zeros(99 * b)
    ap, mrr, hr = compute_metrics(pos, neg, dev, k_list=[10])
    out["constant_scores"] = {"ap": ap, "mrr": mrr, "hr@10": hr[0]}
    # half of the negatives tie with the positive, the other half are lower
    pos = torch.full((b,), 0.5)
    neg = torch.cat([torch.full((50 * b,), 0.5), torch.full((49 * b,), 0.1)])
    ap, mrr, hr = compute_metrics(pos, neg, dev, k_list=[10])
    out["half_tied"] = {"ap": ap, "mrr": mrr, "hr@10": hr[0]}
    out["native_mode"] = "optimistic" if out["constant_scores"]["mrr"] > 0.99 else (
        "pessimistic" if out["constant_scores"]["mrr"] < 0.02 else "other")
    return out


def tie_check_real(pos, neg, label, nb=3):
    """Compare official compute_metrics vs vectorised rules on real batches."""
    import torch

    from utils.util import compute_metrics

    dev = torch.device(device())
    rows = []
    for k in range(nb):
        s = k * L.BS
        p = pos[s : s + L.BS]
        q = np.asarray(neg[s : s + L.BS])
        pt = torch.tensor(p)
        qt = torch.tensor(q.T.reshape(-1).copy())
        ap, mrr, hr = compute_metrics(pt, qt, dev, k_list=[10])
        row = {"batch": k, "official": {"ap": ap, "mrr": mrr, "hr": hr[0]}}
        y = np.concatenate([np.ones(p.size), np.zeros(q.size)])
        row["fast_ap"] = L.fast_ap(y, np.concatenate([p, q.T.reshape(-1)]))
        from sklearn.metrics import average_precision_score

        row["sk_ap"] = float(average_precision_score(y, np.concatenate([p, q.T.reshape(-1)])))
        for tie in ("optimistic", "pessimistic"):
            m, h = L.rank_metrics(p, q, tie, bs=L.BS)
            row[tie] = {"mrr": m, "hr": h}
        row["n_tied_candidates"] = int((q == p[:, None]).sum())
        rows.append(row)
    return {"label": label, "rows": rows}


def main():
    L.CACHE.mkdir(parents=True, exist_ok=True)
    dev = device()
    if not L.TIE_FILE.exists():
        tc = tie_check_synthetic()
        L.TIE_FILE.write_text(json.dumps(tc, indent=2))
        print("tie check:", json.dumps(tc), flush=True)

    for ds in ORDER:
        out_dir = L.CACHE / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "ref.json").exists():
            print(f"[{ds}] cached, skip", flush=True)
            continue
        t0 = time.time()
        if not (out_dir / "w_neg_Test.npy").exists():
            for split in ("Val", "Test"):
                wp, wn = L.compute_weights(ds, split, device=dev)
                np.save(out_dir / f"w_pos_{split}.npy", wp)
                np.save(out_dir / f"w_neg_{split}.npy", wn)
                print(f"[{ds}] weights {split} {wp.shape} {wn.shape} {time.time()-t0:.0f}s", flush=True)
        vwp, vwn = L.cached_weights(ds, "Val")
        twp, twn = L.cached_weights(ds, "Test")
        vtp, vtn = L.load_time_scores(ds, "val", num_neg=1)
        ttp, ttn = L.load_time_scores(ds, "test")
        vsp, vsn, *_ = L.structure_arrays(ds, "val", 1)
        tsp, tsn, srcs, dsts, negs, ts, s_mem_test = L.structure_arrays(ds, "test", L.NUM_NEG)
        s_mem_train = L.load_structure(ds, "train")[4]
        s_mem_val = L.load_structure(ds, "val")[4]
        assert vtp.shape[0] == vsp.shape[0] == vwp.shape[0], (vtp.shape, vsp.shape, vwp.shape)
        assert ttp.shape[0] == tsp.shape[0] == twp.shape[0], (ttp.shape, tsp.shape, twp.shape)
        print(f"[{ds}] loaded n_val={vtp.shape[0]} n_test={ttp.shape[0]} {time.time()-t0:.0f}s", flush=True)

        best_y, best_ap, curve = L.val_select_yita(vwp, vwn[:, :], vtp, vtn, vsp, vsn)
        print(f"[{ds}] val-selected yita={best_y} (val ap {best_ap:.4f}) {time.time()-t0:.0f}s", flush=True)
        rep = reported(ds)
        hp, hn = L.hybrid(twp, twn, ttp, ttn, tsp, tsn, best_y)
        res = {"dataset": ds, "n_val": int(vtp.shape[0]), "n_test": int(ttp.shape[0]),
               "yita_val_selected": best_y, "yita_reported": rep["yita"], "val_ap_curve": curve,
               "reported_hybrid": rep["hybrid"], "reported_structure_globalAP": rep["structure_global"]}
        res["hybrid"] = {t: L.metrics(hp, hn, t) for t in ("optimistic", "pessimistic", "average")}
        if abs(best_y - rep["yita"]) > 1e-12:
            hp2, hn2 = L.hybrid(twp, twn, ttp, ttn, tsp, tsn, rep["yita"])
            res["hybrid_at_reported_yita"] = {t: L.metrics(hp2, hn2, t) for t in ("optimistic", "pessimistic")}
        s32p, s32n = tsp.astype(np.float32), tsn.astype(np.float32)
        res["structure_only"] = {t: L.metrics(s32p, s32n, t) for t in ("optimistic", "pessimistic")}
        res["time_only"] = {t: L.metrics(ttp, ttn, t) for t in ("optimistic", "pessimistic")}
        res["memory_time_module"] = dict(zip(("train", "test"), L.ref_memory(ds)))
        res["memory_structure_module"] = {"train": s_mem_train, "val": s_mem_val, "test": s_mem_test}
        res["tied_candidates_frac_hybrid"] = float((hn == hp[:, None]).mean())
        res["tied_candidates_frac_time"] = float((ttn == ttp[:, None]).mean())
        if ds == "reddit" or ds == "superuser":
            res["tie_check_real_hybrid"] = tie_check_real(hp, hn, f"{ds} hybrid")
        res["seconds"] = time.time() - t0
        (out_dir / "ref.json").write_text(json.dumps(res, indent=2))
        print(f"[{ds}] done: {json.dumps(res['hybrid'])} reported {json.dumps(rep['hybrid'])} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
