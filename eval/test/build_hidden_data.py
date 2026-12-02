#!/usr/bin/env python3
"""Build eval/test/data/ from the full public CSVs (run once; output committed).

    python eval/test/build_hidden_data.py <dir with <ds>/ml_<ds>.csv full files>

Writes, for each hidden dataset, <ds>_test.npz (the test-period events: src,
dst, ts, idx) and manifest.json (row counts, a fingerprint of the visible
pre-test stream, the candidate-pool size).  The visible copies in
data/downloads/ keep only the pre-test rows (data/visible_split.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main(src_dir: Path):
    splits = json.loads((ROOT / "data" / "splits.json").read_text())["datasets"]
    manifest = {}
    for ds, sp in splits.items():
        if not sp["hidden_test"]:
            continue
        df = pd.read_csv(src_dir / ds / f"ml_{ds}.csv")
        assert len(df) == sp["n_rows"], ds
        n_pre = sp["n_train"] + sp["n_val"]
        pre, test = df.iloc[:n_pre], df.iloc[n_pre:]
        assert float(test.ts.values[0]) > sp["test_time"] >= float(pre.ts.values[-1])
        np.savez_compressed(HERE / "data" / f"{ds}_test.npz",
                            src=test.u.values.astype(np.int64), dst=test.i.values.astype(np.int64),
                            ts=test.ts.values.astype(np.float64), idx=test.idx.values.astype(np.int64))
        manifest[ds] = {
            "n_pretest": int(n_pre), "n_test": int(len(test)),
            "max_node_id": int(sp["max_node_id"]),
            "pool_size": int(len(np.unique(df.i.values))),
            "history_fingerprint": {
                "sum_src": int(pre.u.values.astype(np.int64).sum()),
                "sum_dst": int(pre.i.values.astype(np.int64).sum()),
                "sum_ts": float(pre.ts.values.astype(np.float64).sum()),
            },
        }
        print(ds, manifest[ds], flush=True)
    (HERE / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
