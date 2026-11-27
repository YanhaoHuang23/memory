#!/usr/bin/env python3
"""Participant-level paired analysis for CSFT-LOSO SEED-VIG regression.

This utility accepts the matched EmT and EmT+NeuroMem result archives produced
by ``run_seedvig_csft_loso.sh``. It verifies fold pairing and source-only split
metadata before computing paired effect estimates. The primary estimand is
Delta RMSE = RMSE(NeuroMem) - RMSE(EmT), for which negative values favour
NeuroMem.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from scipy.stats import wilcoxon


PROTOCOL = "cross_subject_forward_temporal"
LOWER_IS_BETTER = {"rmse", "mae"}
METRICS = ("rmse", "mae", "pearson", "spearman", "r2")


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def index_folds(result: Dict) -> Dict[str, Dict]:
    """Index one result archive by held-out subject while checking its audit."""
    if result.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected protocol {PROTOCOL}, got {result.get('protocol')}")
    if result.get("train_shuffle") is not False:
        raise ValueError("CSFT paired analysis requires deterministic unshuffled training for both methods.")
    splits = result.get("fold_splits", [])
    metrics = result.get("fold_test_metrics", [])
    audits = result.get("integrity_audits", [])
    if not (len(splits) == len(metrics) == len(audits)):
        raise ValueError("Fold metrics, split metadata and integrity audits are not aligned.")

    indexed = {}
    for split, fold_metrics, audit in zip(splits, metrics, audits):
        target = str(split.get("target_subject"))
        if not audit.get("passed") or audit.get("target_subject") != target:
            raise ValueError(f"Integrity audit failed for target subject {target}.")
        if audit.get("target_calibration_used") is not False:
            raise ValueError(f"Target calibration was used for subject {target}.")
        if audit.get("normalization_fit_partition") != "source_train_only":
            raise ValueError(f"Normalization was not source-only for subject {target}.")
        if audit.get("memory_write_partition") != "source_train_only":
            raise ValueError(f"Memory writing was not source-only for subject {target}.")
        if audit.get("checkpoint_selection_partition") != "source_validation_only":
            raise ValueError(f"Checkpoint selection was not source-validation-only for subject {target}.")
        if target in indexed:
            raise ValueError(f"Duplicate target subject {target} in one result archive.")
        indexed[target] = {"split": split, "metrics": fold_metrics, "audit": audit}
    return indexed


def assert_matched_folds(emt: Dict[str, Dict], memory: Dict[str, Dict]) -> List[str]:
    if set(emt) != set(memory):
        raise ValueError("EmT and NeuroMem archives contain different held-out subjects.")
    subjects = sorted(emt, key=int)
    for subject in subjects:
        left, right = emt[subject]["split"], memory[subject]["split"]
        keys = ("target_subject", "source_subjects", "source_records", "target_records", "record_spans")
        for key in keys:
            if left.get(key) != right.get(key):
                raise ValueError(f"Mismatched {key} for held-out subject {subject}.")
    return subjects


def bootstrap_mean_ci(values: np.ndarray, seed: int, n_resamples: int) -> List[float]:
    rng = np.random.default_rng(seed)
    sample_indices = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[sample_indices].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def paired_summary(values: Iterable[float], metric: str, seed: int, n_resamples: int) -> Dict:
    delta = np.asarray(list(values), dtype=float)
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return {"n": 0}
    alternative = "less" if metric in LOWER_IS_BETTER else "greater"
    try:
        test = wilcoxon(delta, alternative=alternative, method="auto")
        p_value = float(test.pvalue)
        statistic = float(test.statistic)
    except ValueError:
        p_value, statistic = float("nan"), float("nan")
    improved = delta < 0 if metric in LOWER_IS_BETTER else delta > 0
    return {
        "n": int(len(delta)),
        "direction": "negative favours NeuroMem" if metric in LOWER_IS_BETTER else "positive favours NeuroMem",
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "bootstrap_mean_95ci": bootstrap_mean_ci(delta, seed, n_resamples),
        "improved_subjects": int(improved.sum()),
        "improved_fraction": float(improved.mean()),
        "wilcoxon_alternative": alternative,
        "wilcoxon_statistic": statistic,
        "wilcoxon_pvalue": p_value,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired CSFT-LOSO regression analysis.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260908)
    args = parser.parse_args()

    regression_dir = args.run_dir / "regression"
    emt_path = regression_dir / "seedvig_regression_cross_subject_forward_temporal_emt.json"
    memory_path = regression_dir / "seedvig_regression_cross_subject_forward_temporal_memory.json"
    emt, memory = index_folds(load_json(emt_path)), index_folds(load_json(memory_path))
    subjects = assert_matched_folds(emt, memory)

    rows = []
    summaries = {}
    for subject in subjects:
        row = {"target_subject": subject}
        for metric in METRICS:
            base = float(emt[subject]["metrics"].get(metric, float("nan")))
            nm = float(memory[subject]["metrics"].get(metric, float("nan")))
            row[f"emt_{metric}"] = base
            row[f"neuromem_{metric}"] = nm
            row[f"delta_{metric}"] = nm - base
        rows.append(row)
    for metric in METRICS:
        summaries[metric] = paired_summary(
            (row[f"delta_{metric}"] for row in rows), metric, args.seed, args.n_resamples
        )

    out_dir = args.run_dir / "paired_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "csft_loso_regression_per_subject.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = out_dir / "csft_loso_regression_paired_effects.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "protocol": PROTOCOL,
                "primary_endpoint": "delta_rmse",
                "delta_definition": "NeuroMem minus EmT",
                "n_resamples": args.n_resamples,
                "bootstrap_seed": args.seed,
                "subjects": subjects,
                "summaries": summaries,
            },
            handle,
            indent=2,
        )
    print("Saved:", csv_path)
    print("Saved:", summary_path)
    print(json.dumps(summaries["rmse"], indent=2))


if __name__ == "__main__":
    main()
