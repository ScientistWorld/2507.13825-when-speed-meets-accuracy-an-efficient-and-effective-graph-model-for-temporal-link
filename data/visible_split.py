#!/usr/bin/env python3
"""Keep only the rows of a dataset that agents may see (standard library only).

    python3 data/visible_split.py rows <dataset>                 -> visible row count
    python3 data/visible_split.py cut <dataset> <full.csv> <out.csv>

For the hidden-test datasets of data/splits.json the visible part is the
train + validation prefix; the test period is never written to data/.
"""
import json
import os
import sys
from pathlib import Path

SPLITS = Path(__file__).resolve().parent / "splits.json"


def visible_rows(ds: str) -> int:
    return int(json.loads(SPLITS.read_text())["datasets"][ds]["visible_rows"])


def cut(ds: str, full: str, out: str) -> None:
    keep = visible_rows(ds)
    tmp = out + ".tmp"
    n = 0
    with open(full, "r") as fi, open(tmp, "w") as fo:
        fo.write(fi.readline())
        for line in fi:
            if n == keep:
                break
            fo.write(line)
            n += 1
    if n != keep:
        os.remove(tmp)
        sys.exit(f"{full}: only {n} data rows, expected at least {keep}")
    os.replace(tmp, out)
    print(f"{ds}: kept {keep} visible rows -> {out}")


if __name__ == "__main__":
    if sys.argv[1] == "rows":
        print(visible_rows(sys.argv[2]))
    elif sys.argv[1] == "cut":
        cut(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
