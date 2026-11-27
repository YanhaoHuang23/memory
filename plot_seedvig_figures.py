import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric_mean(data, key):
    item = data["test_metrics"].get(key)
    return None if item is None else item.get("mean")


def collect_predictions(data):
    y_true, y_pred, y_prob, sim = [], [], [], []
    for fold in data.get("predictions", []):
        y_true.extend(fold.get("y_true", []))
        y_pred.extend(fold.get("y_pred", []))
        y_prob.extend(fold.get("y_prob", []))
        sim.extend(fold.get("memory_similarity", []))
    return np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob), np.asarray(sim)


def bar_labels(ax, values, fmt="{:.2f}"):
    for i, v in enumerate(values):
        if v is None or np.isnan(v):
            continue
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8)


def plot_regression(run_dir: Path, fig_dir: Path):
    paths = sorted((run_dir / "regression").glob("*.json"))
    rows = []
    for path in paths:
        data = load_json(path)
        rows.append((data["protocol"], "NeuroMem" if data["method"] == "memory" else "EmT", data))

    protocols = ["official5fold", "loso_subject", "forward_temporal"]
    methods = ["EmT", "NeuroMem"]
    x = np.arange(len(protocols))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric, title in [(axes[0], "rmse", "PERCLOS RMSE"), (axes[1], "pearson", "Pearson r")]:
        for j, method in enumerate(methods):
            vals = []
            for protocol in protocols:
                hit = next((d for p, m, d in rows if p == protocol and m == method), None)
                vals.append(metric_mean(hit, metric) if hit else np.nan)
            offset = (j - 0.5) * width
            ax.bar(x + offset, vals, width, label=method)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["official 5-fold", "LOSO", "forward"], rotation=15, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Lower is better")
    axes[1].set_ylabel("Higher is better")
    axes[0].legend(frameon=False)
    fig.savefig(fig_dir / "seedvig_regression_metrics.png", dpi=220)
    plt.close(fig)

    emt = load_json(run_dir / "regression" / "seedvig_regression_forward_temporal_emt.json")
    mem = load_json(run_dir / "regression" / "seedvig_regression_forward_temporal_memory.json")
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=False, constrained_layout=True)
    for ax, fold_idx in zip(axes, range(3)):
        yt = np.asarray(emt["predictions"][fold_idx]["y_true"])
        yp_emt = np.asarray(emt["predictions"][fold_idx]["y_pred"])
        yp_mem = np.asarray(mem["predictions"][fold_idx]["y_pred"])
        ax.plot(yt, color="black", linewidth=1.8, label="True")
        ax.plot(yp_emt, color="#4C78A8", linewidth=1.4, label="EmT")
        ax.plot(yp_mem, color="#F58518", linewidth=1.4, label="NeuroMem")
        ax.set_title(f"Forward temporal fold {fold_idx}")
        ax.set_ylabel("PERCLOS")
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, ncol=3)
    axes[-1].set_xlabel("Test sequence index")
    fig.savefig(fig_dir / "seedvig_forward_regression_trajectories.png", dpi=220)
    plt.close(fig)


def plot_classification(run_dir: Path, fig_dir: Path):
    paths = sorted((run_dir / "classification").glob("*.json"))
    rows = []
    for path in paths:
        data = load_json(path)
        rows.append((data["protocol"], float(data["threshold"]), "NeuroMem" if data["method"] == "memory" else "EmT", data))

    thresholds = [0.35, 0.4, 0.5]
    protocols = ["loso_subject", "forward_temporal"]
    methods = ["EmT", "NeuroMem"]
    metrics = [("acc", "ACC"), ("bal_acc", "Balanced ACC"), ("macro_f1", "Macro-F1"), ("auroc", "AUROC")]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        for protocol in protocols:
            for method in methods:
                vals = []
                for thr in thresholds:
                    hit = next((d for p, t, m, d in rows if p == protocol and abs(t - thr) < 1e-8 and m == method), None)
                    vals.append(100.0 * metric_mean(hit, metric) if hit else np.nan)
                label = f"{protocol.replace('_', ' ')} {method}"
                ax.plot(thresholds, vals, marker="o", linewidth=1.8, label=label)
        ax.set_title(title)
        ax.set_xlabel("Fatigue threshold")
        ax.set_ylabel("%")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(fig_dir / "seedvig_classification_threshold_metrics.png", dpi=220)
    plt.close(fig)

    for protocol in protocols:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
        for method, color in [("EmT", "#4C78A8"), ("NeuroMem", "#F58518")]:
            hit = next((d for p, t, m, d in rows if p == protocol and abs(t - 0.5) < 1e-8 and m == method), None)
            if hit is None:
                continue
            y_true, _, y_prob, _ = collect_predictions(hit)
            if len(np.unique(y_true)) > 1:
                fpr, tpr, _ = roc_curve(y_true, y_prob)
                prec, rec, _ = precision_recall_curve(y_true, y_prob)
                prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="uniform")
                axes[0].plot(fpr, tpr, color=color, label=method)
                axes[1].plot(rec, prec, color=color, label=method)
                axes[2].plot(prob_pred, prob_true, marker="o", color=color, label=method)
        axes[0].plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
        axes[2].plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
        for ax, title, xlabel, ylabel in [
            (axes[0], "ROC curve", "False positive rate", "True positive rate"),
            (axes[1], "Precision-recall curve", "Recall", "Precision"),
            (axes[2], "Calibration curve", "Predicted probability", "Observed frequency"),
        ]:
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.legend(frameon=False)
        fig.savefig(fig_dir / f"seedvig_{protocol}_thr0p5_curves.png", dpi=220)
        plt.close(fig)

    mem = load_json(run_dir / "classification" / "seedvig_classification_forward_temporal_thr0p5_memory.json")
    sims = []
    for fold in mem.get("predictions", []):
        cur = [v for v in fold.get("memory_similarity", []) if v == v]
        if cur:
            sims.append(np.asarray(cur))
    if sims:
        max_len = max(len(v) for v in sims)
        mat = np.full((len(sims), max_len), np.nan)
        for i, vals in enumerate(sims):
            mat[i, : len(vals)] = vals
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        x = np.arange(len(mean))
        fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
        ax.plot(x, mean, color="#F58518", label="Mean similarity")
        ax.fill_between(x, mean - std, mean + std, color="#F58518", alpha=0.2, linewidth=0)
        ax.set_title("NeuroMem read similarity over forward temporal tests")
        ax.set_xlabel("Test sequence index")
        ax.set_ylabel("Similarity")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.savefig(fig_dir / "seedvig_memory_similarity_forward_thr0p5.png", dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_regression(run_dir, fig_dir)
    plot_classification(run_dir, fig_dir)
    print("Figures saved:", fig_dir)


if __name__ == "__main__":
    main()
