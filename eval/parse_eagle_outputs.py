#!/usr/bin/env python3
"""Parse EAGLE run artifacts into the benchmark scores contract."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
HYBRID_RE = re.compile(
    rf"Test:\s*ap:\s*({NUM}),\s*mrr:\s*({NUM}),\s*hr@10:\s*({NUM})"
)
MEM_RE = re.compile(
    rf"memory_train:\s*({NUM}).*memory_test:\s*({NUM})"
)


def parse_last_match(pattern: re.Pattern[str], text: str, label: str) -> tuple[float, ...]:
    matches = pattern.findall(text)
    if not matches:
        raise RuntimeError(f"Could not find {label} in method outputs")
    last = matches[-1]
    if isinstance(last, str):
        last = (last,)
    return tuple(float(x) for x in last)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="wikipedia")
    parser.add_argument("--outputs-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()

    hybrid_log = args.outputs_dir / "hybrid.log"
    time_log = args.outputs_dir / "time.log"
    if not hybrid_log.exists():
        raise FileNotFoundError(hybrid_log)
    if not time_log.exists():
        raise FileNotFoundError(time_log)

    ap, mrr, hr10 = parse_last_match(HYBRID_RE, hybrid_log.read_text(), "hybrid metrics")
    mem_train, mem_infer = parse_last_match(MEM_RE, time_log.read_text(), "memory metrics")

    dataset_key = {"Contacts": "contacts"}.get(args.dataset, args.dataset)
    experiment = f"{dataset_key}_link_prediction"
    if args.scores.exists():
        scores = json.loads(args.scores.read_text())
    else:
        scores = {"experiments": {}}

    scores.setdefault("experiments", {})[experiment] = {
        "results": {
            "EAGLE_Hybrid": {
                "ap": ap * 100.0,
                "mrr": mrr * 100.0,
                "hr_at_10": hr10 * 100.0,
                "train_peak_mem_mb": mem_train,
                "infer_peak_mem_mb": mem_infer,
            }
        }
    }

    if args.dataset == "wikipedia" and experiment != "wikipedia_link_prediction":
        raise AssertionError("Unexpected Wikipedia experiment key")
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
