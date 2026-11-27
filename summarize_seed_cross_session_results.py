import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Optional


METRICS = ["acc", "bal_acc", "macro_f1", "auroc"]
METRIC_LABELS = {
    "acc": "ACC",
    "bal_acc": "Bal. Acc.",
    "macro_f1": "Macro-F1",
    "auroc": "AUROC",
}


def finite_values(values: Iterable[Optional[float]]) -> List[float]:
    out = []
    for value in values:
        if value is None:
            continue
        value = float(value)
        if math.isnan(value):
            continue
        out.append(value)
    return out


def summarize_values(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    values = finite_values(values)
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": mean(values), "std": pstdev(values) if len(values) > 1 else 0.0, "n": len(values)}


def fmt_percent(mean_value: Optional[float], std_value: Optional[float]) -> str:
    if mean_value is None:
        return ""
    if std_value is None:
        return f"{mean_value * 100:.2f}"
    return f"{mean_value * 100:.2f}+/-{std_value * 100:.2f}"


def fmt_delta(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value * 100:+.2f}"


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_markdown(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_result(path: Path, method: str) -> Dict:
    data = json.load(path.open("r", encoding="utf-8"))
    folds = data.get("cross_session", {}).get("fold_test_metrics", [])
    splits = data.get("cross_session", {}).get("fold_splits", [])

    by_target = defaultdict(list)
    for metric, split in zip(folds, splits):
        by_target[str(split.get("target_session"))].append(metric)

    row = {
        "dataset": data.get("dataset", "SEED"),
        "method": method,
        "path": str(path),
        "overall": {},
        "by_target": {},
    }
    for metric in METRICS:
        row["overall"][metric] = summarize_values(fold.get(metric) for fold in folds)
    for target_session, target_folds in sorted(by_target.items()):
        row["by_target"][target_session] = {}
        for metric in METRICS:
            row["by_target"][target_session][metric] = summarize_values(
                fold.get(metric) for fold in target_folds
            )
    return row


def collect_rows(run_dir: Path) -> List[Dict]:
    expected = [
        ("Original EmT", run_dir / "seed_cross_session_original_emt.json"),
        ("OnlineMemory", run_dir / "seed_cross_session_memory_old_m32_noshuffle.json"),
    ]
    rows = []
    missing = []
    for method, path in expected:
        if path.exists():
            rows.append(load_result(path, method))
        else:
            missing.append(path)
    if missing:
        print("Missing result files:")
        for path in missing:
            print("  ", path)
    return rows


def build_overall_acc_rows(rows: List[Dict]) -> List[Dict]:
    grouped = {row["method"]: row for row in rows}
    original = grouped.get("Original EmT")
    memory = grouped.get("OnlineMemory")
    original_acc = original["overall"]["acc"] if original else {"mean": None, "std": None}
    memory_acc = memory["overall"]["acc"] if memory else {"mean": None, "std": None}
    delta = None
    if original_acc["mean"] is not None and memory_acc["mean"] is not None:
        delta = memory_acc["mean"] - original_acc["mean"]
    return [{
        "Dataset": "SEED",
        "Protocol": "Cross-session leave-one-session-out",
        "Original EmT ACC": fmt_percent(original_acc["mean"], original_acc["std"]),
        "OnlineMemory ACC": fmt_percent(memory_acc["mean"], memory_acc["std"]),
        "Delta": fmt_delta(delta),
    }]


def build_session_acc_rows(rows: List[Dict]) -> List[Dict]:
    grouped = {row["method"]: row for row in rows}
    original = grouped.get("Original EmT")
    memory = grouped.get("OnlineMemory")
    sessions = sorted(set((original or {}).get("by_target", {}).keys()) | set((memory or {}).get("by_target", {}).keys()))
    out = []
    for target_session in sessions:
        original_acc = (original or {}).get("by_target", {}).get(target_session, {}).get("acc", {"mean": None, "std": None})
        memory_acc = (memory or {}).get("by_target", {}).get(target_session, {}).get("acc", {"mean": None, "std": None})
        delta = None
        if original_acc["mean"] is not None and memory_acc["mean"] is not None:
            delta = memory_acc["mean"] - original_acc["mean"]
        train_sessions = ",".join([s for s in ["1", "2", "3"] if s != target_session])
        out.append({
            "Dataset": "SEED",
            "Split": f"CS-{target_session}",
            "Train Sessions": train_sessions,
            "Test Session": target_session,
            "Original EmT ACC": fmt_percent(original_acc["mean"], original_acc["std"]),
            "OnlineMemory ACC": fmt_percent(memory_acc["mean"], memory_acc["std"]),
            "Delta": fmt_delta(delta),
        })
    return out


def build_full_rows(rows: List[Dict]) -> List[Dict]:
    out = []
    for row in rows:
        overall = {"Dataset": "SEED", "Split": "Overall", "Method": row["method"]}
        for metric in METRICS:
            item = row["overall"][metric]
            overall[METRIC_LABELS[metric]] = fmt_percent(item["mean"], item["std"])
        out.append(overall)
        for target_session, metrics in row["by_target"].items():
            split_row = {"Dataset": "SEED", "Split": f"CS-{target_session}", "Method": row["method"]}
            for metric in METRICS:
                item = metrics[metric]
                split_row[METRIC_LABELS[metric]] = fmt_percent(item["mean"], item["std"])
            out.append(split_row)
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize SEED cross-session fixed32 comparison results.")
    parser.add_argument("--run_dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    summary_dir = run_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(run_dir)
    overall_acc_rows = build_overall_acc_rows(rows)
    session_acc_rows = build_session_acc_rows(rows)
    full_rows = build_full_rows(rows)

    write_csv(
        summary_dir / "paper_acc_table.csv",
        overall_acc_rows,
        ["Dataset", "Protocol", "Original EmT ACC", "OnlineMemory ACC", "Delta"],
    )
    write_markdown(
        summary_dir / "paper_acc_table.md",
        ["Dataset", "Protocol", "Original EmT ACC", "OnlineMemory ACC", "Delta"],
        [[r["Dataset"], r["Protocol"], r["Original EmT ACC"], r["OnlineMemory ACC"], r["Delta"]] for r in overall_acc_rows],
    )

    session_fields = ["Dataset", "Split", "Train Sessions", "Test Session", "Original EmT ACC", "OnlineMemory ACC", "Delta"]
    write_csv(summary_dir / "session_acc_table.csv", session_acc_rows, session_fields)
    write_markdown(
        summary_dir / "session_acc_table.md",
        session_fields,
        [[row[field] for field in session_fields] for row in session_acc_rows],
    )

    full_fields = ["Dataset", "Split", "Method", "ACC", "Bal. Acc.", "Macro-F1", "AUROC"]
    write_csv(summary_dir / "full_metrics_table.csv", full_rows, full_fields)
    write_markdown(
        summary_dir / "full_metrics_table.md",
        full_fields,
        [[row[field] for field in full_fields] for row in full_rows],
    )

    print("Saved:")
    print(" ", summary_dir / "paper_acc_table.md")
    print(" ", summary_dir / "paper_acc_table.csv")
    print(" ", summary_dir / "session_acc_table.md")
    print(" ", summary_dir / "session_acc_table.csv")
    print(" ", summary_dir / "full_metrics_table.md")
    print(" ", summary_dir / "full_metrics_table.csv")


if __name__ == "__main__":
    main()
