#!/usr/bin/env python3
"""Write data/splits.json: the fixed chronological 70/15/15 split of every dataset.

Run once on the full public CSVs (already done; the result is committed).
Split points follow the official code: val_time, test_time =
np.quantile(ts, [0.70, 0.85]); train = ts <= val_time, validation =
val_time < ts <= test_time, test = ts > test_time.  Streams are sorted by time,
so the splits are stored as row counts (prefixes of the CSV).

``hidden_test`` datasets keep only their pre-test rows in data/downloads/; their
test period is held by the hidden evaluator.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["wikipedia", "reddit", "lastfm", "askubuntu", "superuser", "Contacts", "wikitalk"]
HIDDEN_TEST = {"superuser", "wikitalk", "Contacts"}


def main(src_dir: Path):
    out = {"_doc": __doc__.strip().splitlines()[0], "datasets": {}}
    for ds in DATASETS:
        df = pd.read_csv(src_dir / ds / f"ml_{ds}.csv")
        ts = df.ts.values.astype(np.float64)
        assert np.all(np.diff(ts) >= 0), f"{ds}: not sorted by time"
        val_time, test_time = (float(x) for x in np.quantile(ts, [0.70, 0.85]))
        n_train = int((ts <= val_time).sum())
        n_val = int(((ts > val_time) & (ts <= test_time)).sum())
        n_test = int((ts > test_time).sum())
        assert n_train + n_val + n_test == len(ts)
        out["datasets"][ds] = {
            "val_time": val_time, "test_time": test_time,
            "n_rows": int(len(ts)), "n_train": n_train, "n_val": n_val, "n_test": n_test,
            "max_node_id": int(max(df.u.max(), df.i.max())),
            "hidden_test": ds in HIDDEN_TEST,
            "visible_rows": n_train + n_val if ds in HIDDEN_TEST else int(len(ts)),
        }
        print(ds, out["datasets"][ds], flush=True)
    (ROOT / "data" / "splits.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "downloads")
