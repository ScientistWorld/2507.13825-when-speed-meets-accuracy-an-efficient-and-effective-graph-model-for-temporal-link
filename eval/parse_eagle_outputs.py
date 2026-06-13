#!/usr/bin/env python3
"""Convert method output artifacts into the benchmark scores contract.

Preferred method-neutral artifact:

    metrics.json
    {
      "method": "MyMethod",
      "metrics": {
        "ap": 86.5,
        "mrr": 88.9,
        "hr_at_10": 94.0,
        "train_peak_mem_mb": 610.9,
        "infer_peak_mem_mb": 1929.1
      }
    }

The values above use the same scale as scoring/reference.json: AP/MRR/HR@10
are percentages, and memory values are MB. For backward compatibility with the
paper reproduction, this evaluator also parses the official EAGLE log files
(`hybrid.log` and `time.log`) when metrics.json is absent.
"""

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


def experiment_key(dataset: str) -> str:
    dataset_key = {"Contacts": "contacts"}.get(dataset, dataset)
    return f"{dataset_key}_link_prediction"


def parse_last_match(pattern: re.Pattern[str], text: str, label: str) -> tuple[float, ...]:
    matches = pattern.findall(text)
    if not matches:
        raise RuntimeError(f"Could not find {label} in method outputs")
    last = matches[-1]
    if isinstance(last, str):
        last = (last,)
    return tuple(float(x) for x in last)


def parse_metrics_json(path: Path, method_name: str) -> tuple[str, dict[str, dict[str, float]]]:
    payload = json.loads(path.read_text())

    if "experiments" in payload:
        if len(payload["experiments"]) != 1:
            raise ValueError("metrics.json with 'experiments' must contain exactly one experiment")
        experiment, body = next(iter(payload["experiments"].items()))
        return experiment, body["results"]

    experiment = payload.get("experiment")
    if not experiment:
        dataset = payload.get("dataset")
        if not dataset:
            raise ValueError("metrics.json must include either 'experiment' or 'dataset'")
        experiment = experiment_key(dataset)

    if "results" in payload:
        return experiment, payload["results"]

    method = payload.get("method", method_name)
    if "metrics" not in payload:
        raise ValueError("metrics.json must include 'metrics' or 'results'")
    return experiment, {method: payload["metrics"]}


def parse_legacy_eagle_logs(outputs_dir: Path, method_name: str) -> dict[str, dict[str, float]]:
    hybrid_log = outputs_dir / "hybrid.log"
    time_log = outputs_dir / "time.log"
    if not hybrid_log.exists():
        raise FileNotFoundError(hybrid_log)
    if not time_log.exists():
        raise FileNotFoundError(time_log)

    ap, mrr, hr10 = parse_last_match(HYBRID_RE, hybrid_log.read_text(), "hybrid metrics")
    mem_train, mem_infer = parse_last_match(MEM_RE, time_log.read_text(), "memory metrics")
    return {
        method_name: {
            "ap": ap * 100.0,
            "mrr": mrr * 100.0,
            "hr_at_10": hr10 * 100.0,
            "train_peak_mem_mb": mem_train,
            "infer_peak_mem_mb": mem_infer,
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="wikipedia")
    parser.add_argument("--outputs-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--method-name", default="EAGLE_Hybrid")
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=None,
        help="Optional method-neutral metrics artifact. Defaults to <outputs-dir>/metrics.json.",
    )
    args = parser.parse_args()

    metrics_file = args.metrics_file or (args.outputs_dir / "metrics.json")
    if metrics_file.exists():
        experiment, results = parse_metrics_json(metrics_file, args.method_name)
    else:
        experiment = experiment_key(args.dataset)
        results = parse_legacy_eagle_logs(args.outputs_dir, args.method_name)

    if args.scores.exists():
        scores = json.loads(args.scores.read_text())
    else:
        scores = {"experiments": {}}

    experiment_scores = scores.setdefault("experiments", {}).setdefault(experiment, {"results": {}})
    experiment_scores.setdefault("results", {}).update(results)

    if args.dataset == "wikipedia" and experiment != "wikipedia_link_prediction":
        raise AssertionError("Unexpected Wikipedia experiment key")
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
