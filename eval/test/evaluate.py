#!/usr/bin/env python3
"""Held-out test-slice evaluator for the EAGLE link-prediction gym.

This evaluator scores pre-generated method artifacts only. It uses the train
score file, when present, to require the same set of method keys on test.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


TEST_DATASETS = ("reddit", "superuser", "wikitalk")
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
HYBRID_RE = re.compile(
    rf"Test:\s*ap:\s*({NUM}),\s*mrr:\s*({NUM}),\s*hr@10:\s*({NUM})"
)
MEM_RE = re.compile(rf"memory_train:\s*({NUM}).*memory_test:\s*({NUM})")
LEGACY_METHOD_ALIASES = {"eagle": "EAGLE_Hybrid"}
REQUIRED_METRICS = ("ap", "mrr", "hr_at_10", "train_peak_mem_mb", "infer_peak_mem_mb")
PERCENT_METRICS = {"ap", "mrr", "hr_at_10"}


def experiment_key(dataset: str) -> str:
    dataset_key = {"Contacts": "contacts"}.get(dataset, dataset)
    return f"{dataset_key}_link_prediction"


def numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if key in REQUIRED_METRICS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }


def parse_last_match(pattern: re.Pattern[str], text: str, label: str) -> tuple[float, ...]:
    matches = pattern.findall(text)
    if not matches:
        raise RuntimeError(f"Could not find {label} in method outputs")
    last = matches[-1]
    if isinstance(last, str):
        last = (last,)
    return tuple(float(x) for x in last)


def infer_method_name(artifact_dir: Path, dataset: str | None, explicit: str | None) -> str:
    if explicit:
        return explicit

    raw = artifact_dir.name
    if dataset and artifact_dir.name == dataset and artifact_dir.parent.name:
        raw = artifact_dir.parent.name
    return LEGACY_METHOD_ALIASES.get(raw, raw)


def parse_metrics_payload(
    payload: dict[str, Any],
    fallback_method: str,
) -> dict[str, dict[str, dict[str, float]]]:
    parsed: dict[str, dict[str, dict[str, float]]] = {}

    if isinstance(payload.get("experiments"), dict):
        for experiment, body in payload["experiments"].items():
            if not isinstance(body, dict):
                continue
            raw_results = body.get("results", body)
            if not isinstance(raw_results, dict):
                continue
            for method, metrics in raw_results.items():
                if method.startswith("_") or not isinstance(metrics, dict):
                    continue
                clean = numeric_metrics(metrics)
                if clean:
                    parsed.setdefault(experiment, {})[method] = clean
        return parsed

    experiment = payload.get("experiment")
    if not experiment:
        dataset = payload.get("dataset")
        if not dataset:
            raise ValueError("metrics.json must include 'experiment', 'dataset', or 'experiments'")
        experiment = experiment_key(str(dataset))

    if isinstance(payload.get("results"), dict):
        for method, metrics in payload["results"].items():
            if method.startswith("_") or not isinstance(metrics, dict):
                continue
            clean = numeric_metrics(metrics)
            if clean:
                parsed.setdefault(experiment, {})[method] = clean
        return parsed

    if not isinstance(payload.get("metrics"), dict):
        raise ValueError("metrics.json must include 'metrics', 'results', or 'experiments'")

    method = str(payload.get("method") or fallback_method)
    parsed.setdefault(str(experiment), {})[method] = numeric_metrics(payload["metrics"])
    return parsed


def parse_metrics_json(
    metrics_file: Path,
    fallback_method: str,
) -> dict[str, dict[str, dict[str, float]]]:
    payload = json.loads(metrics_file.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{metrics_file} must contain a JSON object")
    return parse_metrics_payload(payload, fallback_method)


def parse_legacy_eagle_logs(
    dataset: str,
    artifact_dir: Path,
    method_name: str | None,
) -> dict[str, dict[str, dict[str, float]]]:
    hybrid_log = artifact_dir / "hybrid.log"
    time_log = artifact_dir / "time.log"
    if not hybrid_log.exists() or not time_log.exists():
        return {}

    ap, mrr, hr10 = parse_last_match(HYBRID_RE, hybrid_log.read_text(), "hybrid metrics")
    mem_train, mem_infer = parse_last_match(MEM_RE, time_log.read_text(), "memory metrics")
    method = infer_method_name(artifact_dir, dataset, method_name)
    return {
        experiment_key(dataset): {
            method: {
                "ap": ap * 100.0,
                "mrr": mrr * 100.0,
                "hr_at_10": hr10 * 100.0,
                "train_peak_mem_mb": mem_train,
                "infer_peak_mem_mb": mem_infer,
            }
        }
    }


def merge_scores(
    target: dict[str, dict[str, dict[str, float]]],
    source: dict[str, dict[str, dict[str, float]]],
    allowed_experiments: set[str],
    method_filter: str | None,
) -> None:
    for experiment, results in source.items():
        if experiment not in allowed_experiments:
            continue
        for method, metrics in results.items():
            if method_filter and method != method_filter:
                continue
            if metrics:
                target.setdefault(experiment, {})[method] = metrics


def parse_artifact_dir(
    dataset: str,
    artifact_dir: Path,
    method_name: str | None,
) -> dict[str, dict[str, dict[str, float]]]:
    metrics_file = artifact_dir / "metrics.json"
    if metrics_file.exists():
        fallback = infer_method_name(artifact_dir, dataset, method_name)
        return parse_metrics_json(metrics_file, fallback)
    return parse_legacy_eagle_logs(dataset, artifact_dir, method_name)


def collect_scores(
    datasets: tuple[str, ...],
    outputs_path: Path,
    method_name: str | None,
) -> dict[str, dict[str, dict[str, float]]]:
    allowed = {experiment_key(dataset) for dataset in datasets}
    collected: dict[str, dict[str, dict[str, float]]] = {}

    if outputs_path.is_dir() and (outputs_path / "metrics.json").exists():
        fallback = infer_method_name(outputs_path, None, method_name)
        merge_scores(collected, parse_metrics_json(outputs_path / "metrics.json", fallback), allowed, method_name)

    if len(datasets) == 1 and outputs_path.is_dir():
        dataset = datasets[0]
        merge_scores(collected, parse_artifact_dir(dataset, outputs_path, method_name), allowed, method_name)

    if outputs_path.is_dir():
        for method_dir in sorted(path for path in outputs_path.iterdir() if path.is_dir()):
            root_metrics = method_dir / "metrics.json"
            if root_metrics.exists():
                fallback = infer_method_name(method_dir, None, method_name)
                merge_scores(collected, parse_metrics_json(root_metrics, fallback), allowed, method_name)

            for dataset in datasets:
                dataset_dir = method_dir / dataset
                if dataset_dir.is_dir():
                    merge_scores(
                        collected,
                        parse_artifact_dir(dataset, dataset_dir, method_name),
                        allowed,
                        method_name,
                    )

    missing = [experiment_key(dataset) for dataset in datasets if experiment_key(dataset) not in collected]
    if missing:
        raise RuntimeError(
            "No method artifacts found for test experiment(s): "
            + ", ".join(missing)
            + f" under {outputs_path}"
        )
    return collected


def expected_methods_from_train(train_scores: Path) -> set[str]:
    if not train_scores.exists():
        return set()

    payload = json.loads(train_scores.read_text())
    experiments = payload.get("experiments", payload)
    expected: set[str] = set()
    if not isinstance(experiments, dict):
        return expected

    for exp_data in experiments.values():
        if not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if not isinstance(results, dict):
            continue
        expected.update(method for method in results if not method.startswith("_"))
    return expected


def require_expected_methods(
    scores: dict[str, dict[str, dict[str, float]]],
    expected_methods: set[str],
) -> dict[str, dict[str, dict[str, float]]]:
    if not expected_methods:
        return scores

    filtered: dict[str, dict[str, dict[str, float]]] = {}
    errors: list[str] = []
    for experiment, results in scores.items():
        available = {method for method in results if not method.startswith("_")}
        missing = sorted(expected_methods - available)
        if missing:
            errors.append(f"{experiment}: missing method artifact(s) {missing}")
        filtered[experiment] = {
            method: metrics
            for method, metrics in results.items()
            if method in expected_methods
        }

    if errors:
        raise RuntimeError(
            "Held-out test must score every method seen on train. "
            + "; ".join(errors)
        )
    return filtered


def validate_complete_metrics(
    collected: dict[str, dict[str, dict[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    errors: list[str] = []
    for experiment, results in collected.items():
        for method, metrics in results.items():
            missing = [metric for metric in REQUIRED_METRICS if metric not in metrics]
            if missing:
                errors.append(f"{experiment}.{method}: missing required metric(s) {missing}")
                continue

            for metric, value in metrics.items():
                if not math.isfinite(value):
                    errors.append(f"{experiment}.{method}.{metric}: must be finite")
                elif metric in PERCENT_METRICS and not 0.0 <= value <= 100.0:
                    errors.append(f"{experiment}.{method}.{metric}: must be a percentage in [0, 100]")
                elif metric.endswith("_mem_mb") and value < 0.0:
                    errors.append(f"{experiment}.{method}.{metric}: memory must be non-negative")

    if errors:
        raise RuntimeError(
            "Held-out test slice requires every method artifact to report "
            "effectiveness and memory constraint metrics. " + "; ".join(errors)
        )
    return collected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="all")
    parser.add_argument("outputs_path", nargs="?", type=Path, default=Path("outputs"))
    parser.add_argument("--method-name", default=None)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--train-scores", type=Path, required=True)
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = TEST_DATASETS
    else:
        if args.dataset not in TEST_DATASETS:
            parser.error(
                f"'{args.dataset}' is not in the held-out test slice. "
                f"Choose one of: {', '.join(TEST_DATASETS)}"
            )
        datasets = (args.dataset,)

    expected = {args.method_name} if args.method_name else expected_methods_from_train(args.train_scores)
    collected = validate_complete_metrics(
        require_expected_methods(
            collect_scores(datasets, args.outputs_path, args.method_name),
            expected,
        )
    )

    scores = {"_slice": "test", "experiments": {}}
    for experiment, results in collected.items():
        scores["experiments"][experiment] = {"_slice": "test", "results": results}

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
