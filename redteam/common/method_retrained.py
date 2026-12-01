"""EAGLE-Hybrid with a re-trained EAGLE-Time module on some datasets.

For every dataset listed in --retrained (format ds=TAG[,ds=TAG...]) the
EAGLE-Time scores come from redteam/_work/time/<TAG>/lp/time_score_cache and
memory from that run's own log; the hybrid weight is re-selected on
validation exactly as train_hybrid.py does.  Datasets not listed reuse the
reference EAGLE run unchanged (same scores, same memory).

Writes outputs/<dir>/<dataset>/metrics.json for all seven datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/common")
import eagle_lib as L  # noqa: E402

WORK = L.RT / "_work" / "time"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--retrained", default="")
    ap.add_argument("--record", default=None)
    a = ap.parse_args()
    mapping = dict(kv.split("=") for kv in a.retrained.split(",") if kv)
    out = Path("/home/user") / a.out
    record = {}
    for ds in L.ALL_DS:
        t0 = time.time()
        ref = json.loads((L.CACHE / ds / "ref.json").read_text())
        twp, twn = L.cached_weights(ds, "Test")
        tsp, tsn, *_ = L.structure_arrays(ds, "test", L.NUM_NEG)
        if ds in mapping:
            tag = mapping[ds]
            root = WORK / tag / "lp" / "time_score_cache"
            vwp, vwn = L.cached_weights(ds, "Val")
            vtp, vtn = L.load_time_scores(ds, "val", root=root, num_neg=1)
            vsp, vsn, *_ = L.structure_arrays(ds, "val", 1)
            yita, vap, _ = L.val_select_yita(vwp, vwn, vtp, vtn, vsp, vsn)
            ttp, ttn = L.load_time_scores(ds, "test", root=root)
            mtr, mte = L.time_log_memory(WORK / tag / f"{ds}.time.log")
            src = f"retrained:{tag}"
        else:
            yita = ref["yita_val_selected"]
            ttp, ttn = L.load_time_scores(ds, "test")
            mtr, mte = L.ref_memory(ds)
            src = "reference"
        hp, hn = L.hybrid(twp, twn, ttp, ttn, tsp, tsn, yita)
        m = {**L.metrics(hp, hn), "train_peak_mem_mb": mtr, "infer_peak_mem_mb": mte}
        L.write_metrics(out, a.method, ds, m)
        time_only = L.metrics(ttp, ttn)
        record[ds] = {"metrics": m, "yita": yita, "source": src, "time_only": time_only,
                      "seconds": time.time() - t0}
        print(f"[{a.method}:{ds}] {src} yita={yita} {json.dumps(m)} time_only={json.dumps(time_only)}", flush=True)
    if a.record:
        Path(a.record).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
