"""Subject-level paired statistics for controlled single-seed EmT/NeuroMem runs.

The script deliberately treats a fixed model seed as one experimental repeat.
It does not represent a multi-seed robustness analysis.  For SEED, session
values are first averaged within each participant, yielding 15 independent
participant-level paired values.  DREAMER uses one paired held-out metric per
participant (n=23).  This avoids treating EEG windows as independent samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon


METRICS = ("acc", "bal_acc", "macro_f1", "auroc")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric_at(item, metric):
    if metric in item:
        return float(item[metric])
    if "test_metrics" in item and metric in item["test_metrics"]:
        return float(item["test_metrics"][metric])
    raise KeyError(f"{metric} missing from {item.keys()}")


def seed_subject_values(payload, metric):
    """Average the three session-specific held-out values per SEED subject."""
    grouped = {}
    for session_name, session in payload["sessions"].items():
        metrics = session["fold_test_metrics"]
        splits = session.get("fold_splits", [])
        if len(metrics) != len(splits):
            raise ValueError(f"SEED session {session_name}: metric/split length mismatch")
        for result, split in zip(metrics, splits):
            name = split["test_subject"]
            subject = re.match(r"(\d+)_", name).group(1)
            grouped.setdefault(subject, []).append(metric_at(result, metric))
    return {subject: float(np.mean(values)) for subject, values in grouped.items()}


def dreamer_subject_values(payload, metric):
    metrics = payload["fold_test_metrics"]
    splits = payload["fold_splits"]
    if len(metrics) != len(splits):
        raise ValueError("DREAMER metric/split length mismatch")
    values = {}
    for result, split in zip(metrics, splits):
        values[split["test_subject"]] = metric_at(result, metric)
    return values


def paired(left, right):
    keys = sorted(set(left) & set(right))
    if set(left) != set(right):
        raise ValueError("Models do not contain exactly the same held-out subjects")
    return keys, np.asarray([left[key] for key in keys]), np.asarray([right[key] for key in keys])


def bootstrap_mean_ci(differences, seed, n_bootstrap=10000):
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(n_bootstrap, len(differences)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def rank_biserial(differences):
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def holm_adjust(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    total = len(pvalues)
    for rank, index in enumerate(order):
        candidate = (total - rank) * pvalues[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def summarize_comparison(dataset, task, emt_values, memory_values, metric, seed):
    subjects, emt, memory = paired(emt_values, memory_values)
    diff = memory - emt
    try:
        statistic, pvalue = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="auto")
        statistic, pvalue = float(statistic), float(pvalue)
    except ValueError:
        statistic, pvalue = 0.0, 1.0
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else float("nan")
    dz = float(np.mean(diff) / sd) if sd > 0 else (0.0 if np.mean(diff) == 0 else float("inf"))
    ci_low, ci_high = bootstrap_mean_ci(diff, seed=seed)
    return {
        "dataset": dataset,
        "task": task,
        "metric": metric,
        "n_subjects": len(subjects),
        "emt_mean": float(np.mean(emt)),
        "neuromem_mean": float(np.mean(memory)),
        "mean_difference": float(np.mean(diff)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "wilcoxon_w": statistic,
        "p_raw": pvalue,
        "cohens_dz": dz,
        "rank_biserial_r": float(rank_biserial(diff)),
        "subjects": subjects,
    }


def markdown(rows):
    lines = [
        "# Controlled single-seed paired statistics",
        "",
        "This is a single-seed subject-level analysis. It is not a multi-seed robustness result.",
        "",
        "| Dataset | Task | Metric | n | EmT | NeuroMem | Difference (95% CI) | Wilcoxon p | Holm p | $d_z$ | rank-biserial r |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['task']} | {row['metric']} | {row['n_subjects']} | "
            f"{100*row['emt_mean']:.2f} | {100*row['neuromem_mean']:.2f} | "
            f"{100*row['mean_difference']:.2f} ({100*row['ci_low']:.2f}, {100*row['ci_high']:.2f}) | "
            f"{row['p_raw']:.4g} | {row['p_holm']:.4g} | {row['cohens_dz']:.3f} | {row['rank_biserial_r']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", default="runs/paired_single_seed_stats_20260825")
    args = parser.parse_args()
    root = Path(args.run_dir)
    seed_emt = load(root / "seed" / "emt_seed20.json")
    seed_memory = load(root / "seed" / "neuromem_seed20.json")
    rows = []
    for index, metric in enumerate(METRICS):
        rows.append(summarize_comparison(
            "SEED", "subject-independent LOSO", seed_subject_values(seed_emt, metric),
            seed_subject_values(seed_memory, metric), metric, seed=1000 + index,
        ))
    for task_index, task in enumerate(("valence", "arousal", "dominance")):
        emt = load(root / "dreamer" / f"emt_{task}_seed20.json")
        memory = load(root / "dreamer" / f"neuromem_{task}_seed20.json")
        for metric_index, metric in enumerate(METRICS):
            rows.append(summarize_comparison(
                "DREAMER", task, dreamer_subject_values(emt, metric), dreamer_subject_values(memory, metric),
                metric, seed=2000 + task_index * 100 + metric_index,
            ))
    # One correction family per dataset: four SEED endpoints; 12 DREAMER task-by-metric endpoints.
    for dataset in ("SEED", "DREAMER"):
        indices = [index for index, row in enumerate(rows) if row["dataset"] == dataset]
        corrected = holm_adjust(np.asarray([rows[index]["p_raw"] for index in indices]))
        for index, p_holm in zip(indices, corrected):
            rows[index]["p_holm"] = float(p_holm)
    (root / "paired_single_seed_statistics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (root / "paired_single_seed_statistics.md").write_text(markdown(rows), encoding="utf-8")
    with (root / "paired_single_seed_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [key for key in rows[0] if key != "subjects"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})
    print(markdown(rows))


if __name__ == "__main__":
    main()
