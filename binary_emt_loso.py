import argparse
import copy
import json
import os
import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, Dataset

from EmT import EmT
from loss_utils import make_cross_entropy_loss


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_runtime_device(cuda_device: int):
    global device
    if torch.cuda.is_available():
        torch.cuda.set_device(cuda_device)
        device = torch.device(f"cuda:{cuda_device}")
    else:
        device = torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_subject_npz(npz_path: str):
    z = np.load(npz_path)
    return z["x"], z["y"], z["trial_ids"]


def make_sequences_by_trial(features: np.ndarray, labels: np.ndarray, trial_ids: np.ndarray,
                            seq_len: int, stride: int):
    xs, ys = [], []
    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        x_trial = features[mask]
        y_trial = labels[mask]

        n = x_trial.shape[0]
        if n < seq_len:
            continue

        for start in range(0, n - seq_len + 1, stride):
            end = start + seq_len
            y_seg = y_trial[start:end]
            if np.all(y_seg == y_seg[0]):
                xs.append(x_trial[start:end])
                ys.append(y_seg[0])

    if not xs:
        return None, None
    return np.stack(xs, axis=0).astype(np.float32), np.asarray(ys, dtype=np.int64)


def preprocess_subject_npz(npz_path: str, seq_len: int, stride: int):
    x, y, trial_ids = load_subject_npz(npz_path)
    return make_sequences_by_trial(x, y, trial_ids, seq_len=seq_len, stride=stride)


class EEGSeqDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.features[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def make_loader(x, y, batch_size: int, shuffle: bool):
    return DataLoader(
        EEGSeqDataset(x, y),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


def compute_normalization_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flat = x.reshape(-1, x.shape[2], x.shape[3])
    mean = flat.mean(axis=0, keepdims=True).astype(np.float32)
    std = flat.std(axis=0, keepdims=True).astype(np.float32) + 1e-8
    return mean, std


def apply_normalization(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean[None, ...]) / std[None, ...]).astype(np.float32)


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score).astype(np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(y_score):
        j = i + 1
        while j < len(y_score) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j

    rank_sum_pos = ranks[y_true == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0

    recalls, f1s = [], []
    for c in (0, 1):
        tp = float(((y_pred == c) & (y_true == c)).sum())
        fp = float(((y_pred == c) & (y_true != c)).sum())
        fn = float(((y_pred != c) & (y_true == c)).sum())
        support = float((y_true == c).sum())
        recall = tp / support if support > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        recalls.append(recall)
        f1s.append(f1)

    return {
        "acc": acc,
        "bal_acc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "auroc": binary_auroc(y_true, y_score),
    }


def summarize_metric(items: List[Dict[str, float]], key: str) -> Dict[str, Any]:
    values = np.asarray([m[key] for m in items], dtype=np.float64)
    return {
        "mean": float(np.nanmean(values)) if values.size else 0.0,
        "std": float(np.nanstd(values)) if values.size else 0.0,
        "all": [float(v) for v in values],
    }


@torch.no_grad()
def evaluate_with_metrics(loader, model, criterion):
    model.eval()
    total = 0
    running_loss = 0.0
    y_true_all, y_pred_all, y_score_all = [], [], []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        pred = logits.argmax(dim=1)
        score = torch.softmax(logits, dim=1)[:, 1]
        bs = y.numel()

        total += bs
        running_loss += loss.item() * bs
        y_true_all.append(y.detach().cpu().numpy())
        y_pred_all.append(pred.detach().cpu().numpy())
        y_score_all.append(score.detach().cpu().numpy())

    avg_loss = running_loss / total if total else 0.0
    if total == 0:
        return {"loss": avg_loss, "acc": 0.0, "bal_acc": 0.0, "macro_f1": 0.0, "auroc": float("nan")}

    metrics = compute_binary_metrics(
        np.concatenate(y_true_all, axis=0),
        np.concatenate(y_pred_all, axis=0),
        np.concatenate(y_score_all, axis=0),
    )
    metrics["loss"] = float(avg_loss)
    return metrics


def build_model(num_chan: int, num_feat: int, num_class: int, fixed_arch: Dict[str, Any]):
    return EmT(
        layers_graph=(1, 2),
        layers_transformer=4,
        num_adj=2,
        num_chan=num_chan,
        num_feature=num_feat,
        hidden_graph=fixed_arch["hidden_graph"],
        K=fixed_arch["K"],
        num_head=fixed_arch["num_head"],
        dim_head=fixed_arch["dim_head"],
        dropout=fixed_arch["dropout"],
        num_class=num_class,
        graph2token="Linear",
        encoder_type=fixed_arch["encoder_type"],
        alpha=0.25,
    ).to(device)


def split_train_val_by_subject(train_files: List[str], val_ratio: float, split_seed: int):
    n_val = max(1, int(round(len(train_files) * val_ratio)))
    shuffled = train_files.copy()
    rng = random.Random(split_seed)
    rng.shuffle(shuffled)
    val_files = shuffled[:n_val]
    train_only_files = shuffled[n_val:]
    if not train_only_files:
        train_only_files = val_files[:1]
        val_files = shuffled[1:] or train_only_files.copy()
    return sorted(train_only_files), sorted(val_files)


def collect_data_from_files(data_dir: str, file_list: List[str], seq_len: int, stride: int):
    xs, ys = [], []
    for filename in file_list:
        x, y = preprocess_subject_npz(os.path.join(data_dir, filename), seq_len=seq_len, stride=stride)
        if x is not None:
            xs.append(x)
            ys.append(y)
    if not xs:
        return None, None
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def train_one_fold(train_loader, val_loader, model, epochs: int,
                   lr: float, weight_decay: float, patience: int,
                   loss_weighting: str = "none"):
    criterion = make_cross_entropy_loss(train_loader, device, loss_weighting)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_acc = -1.0
    best_val_metrics = None
    best_state = None
    bad_epochs = 0
    history = []

    for ep in range(epochs):
        model.train()
        running_loss, total_samples, train_correct = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = y.numel()
            running_loss += loss.item() * bs
            total_samples += bs
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = running_loss / total_samples if total_samples else 0.0
        train_acc = train_correct / total_samples if total_samples else 0.0
        val_metrics = evaluate_with_metrics(val_loader, model, criterion)
        val_acc = val_metrics["acc"]
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]

        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            best_val_metrics = dict(val_metrics)
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        history.append({
            "epoch": ep,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_metrics["loss"]),
            "val_acc": float(val_metrics["acc"]),
            "val_bal_acc": float(val_metrics["bal_acc"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_auroc": float(val_metrics["auroc"]),
            "lr": float(current_lr),
            "selection_metric": "acc",
        })

        print(
            f"[Epoch {ep:03d}] lr={current_lr:.6f} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_acc={val_metrics['acc']:.4f} "
            f"val_bal_acc={val_metrics['bal_acc']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_auroc={val_metrics['auroc']:.4f} "
            f"best_val_acc={best_val_acc:.4f} bad_epochs={bad_epochs}"
        )

        if bad_epochs >= patience:
            print(f"[Early Stop] epoch={ep:03d}, patience={patience}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_acc, best_val_metrics, history


def run_loso(data_dir: str, seq_len: int, stride: int, epochs: int, seed_base: int,
             batch_size: int, lr: float, weight_decay: float, patience: int,
             val_ratio: float, max_subjects=None, loss_weighting: str = "none"):
    files = sorted([f for f in os.listdir(data_dir) if f.startswith("subject_") and f.endswith(".npz")])
    if max_subjects is not None:
        files = files[:max_subjects]

    fixed_arch = dict(K=2, num_head=8, dim_head=16, hidden_graph=32, dropout=0.25, encoder_type="Cheby")
    test_metrics_all, val_metrics_all, fold_histories, split_records = [], [], [], []

    for fold_idx, test_file in enumerate(files):
        set_seed(seed_base + fold_idx)
        x_te, y_te = preprocess_subject_npz(os.path.join(data_dir, test_file), seq_len=seq_len, stride=stride)
        if x_te is None:
            continue

        candidate_train_files = [f for f in files if f != test_file]
        train_files, val_files = split_train_val_by_subject(
            candidate_train_files,
            val_ratio=val_ratio,
            split_seed=10000 + fold_idx,
        )

        x_tr, y_tr = collect_data_from_files(data_dir, train_files, seq_len=seq_len, stride=stride)
        x_val, y_val = collect_data_from_files(data_dir, val_files, seq_len=seq_len, stride=stride)
        if x_tr is None or x_val is None:
            print(f"[Fold {fold_idx:02d}] skipped because train/val split produced empty data.")
            continue

        mean, std = compute_normalization_stats(x_tr)
        x_tr = apply_normalization(x_tr, mean, std)
        x_val = apply_normalization(x_val, mean, std)
        x_te = apply_normalization(x_te, mean, std)

        tr_loader = make_loader(x_tr, y_tr, batch_size=batch_size, shuffle=True)
        val_loader = make_loader(x_val, y_val, batch_size=batch_size, shuffle=False)
        te_loader = make_loader(x_te, y_te, batch_size=batch_size, shuffle=False)

        model = build_model(
            num_chan=x_tr.shape[2],
            num_feat=x_tr.shape[3],
            num_class=2,
            fixed_arch=fixed_arch,
        )

        print(f"\n[Fold {fold_idx:02d}] test_subject={test_file}")
        print(f"train_subjects={train_files}")
        print(f"val_subjects={val_files}")
        print(f"train={x_tr.shape} val={x_val.shape} test={x_te.shape}")

        model, best_val_acc, best_val_metrics, history = train_one_fold(
            tr_loader,
            val_loader,
            model,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            loss_weighting=loss_weighting,
        )

        criterion = nn.CrossEntropyLoss().to(device)
        test_metrics = evaluate_with_metrics(te_loader, model, criterion)
        test_metrics_all.append(test_metrics)
        val_metrics_all.append(best_val_metrics)
        fold_histories.append(history)
        split_records.append({
            "fold": fold_idx,
            "test_subject": test_file,
            "train_subjects": train_files,
            "val_subjects": val_files,
            "best_val_acc": float(best_val_acc),
            "test_metrics": test_metrics,
        })

        print(
            f"[Fold {fold_idx:02d}] best_val_acc={best_val_acc:.4f} "
            f"test_acc={test_metrics['acc']:.4f} "
            f"test_bal_acc={test_metrics['bal_acc']:.4f} "
            f"test_macro_f1={test_metrics['macro_f1']:.4f} "
            f"test_auroc={test_metrics['auroc']:.4f} "
            f"test_loss={test_metrics['loss']:.4f}"
        )

    test_summary = {
        "acc": summarize_metric(test_metrics_all, "acc"),
        "bal_acc": summarize_metric(test_metrics_all, "bal_acc"),
        "macro_f1": summarize_metric(test_metrics_all, "macro_f1"),
        "auroc": summarize_metric(test_metrics_all, "auroc"),
        "loss": summarize_metric(test_metrics_all, "loss"),
    }
    val_summary = {
        "acc": summarize_metric(val_metrics_all, "acc"),
        "bal_acc": summarize_metric(val_metrics_all, "bal_acc"),
        "macro_f1": summarize_metric(val_metrics_all, "macro_f1"),
        "auroc": summarize_metric(val_metrics_all, "auroc"),
        "loss": summarize_metric(val_metrics_all, "loss"),
    }
    return fixed_arch, test_summary, val_summary, test_metrics_all, fold_histories, split_records


def main():
    parser = argparse.ArgumentParser(description="Original EmT LOSO baseline for binary EEG npz datasets.")
    parser.add_argument("--dataset", type=str, default="binary")
    parser.add_argument("--dimension", type=str, default="unknown")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--seq_len", type=int, required=True)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_subjects", type=int, default=None)
    parser.add_argument("--save_name", type=str, default=None)
    parser.add_argument("--loss_weighting", type=str, default="none", choices=["none", "balanced"])
    parser.add_argument("--cuda_device", type=int, default=0)
    args = parser.parse_args()

    set_runtime_device(args.cuda_device)
    set_seed(args.seed_base)
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("device =", device)

    fixed_arch, test_summary, val_summary, fold_metrics, histories, splits = run_loso(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        stride=args.stride,
        epochs=args.epochs,
        seed_base=args.seed_base,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        val_ratio=args.val_ratio,
        max_subjects=args.max_subjects,
        loss_weighting=args.loss_weighting,
    )

    save_name = args.save_name or (
        f"{args.dataset}_{args.dimension}_Original_EmT_seq{args.seq_len}_stride{args.stride}.json"
    )
    results = {
        "dataset": args.dataset,
        "dimension": args.dimension,
        "model": "Original_EmT",
        "fixed_arch": fixed_arch,
        "selection_metric": "validation_acc",
        "test_metrics": test_summary,
        "val_metrics": val_summary,
        "fold_test_metrics": fold_metrics,
        "fold_splits": splits,
        "fold_histories": histories,
        "protocol": {
            "split": "subject_level_LOSO",
            "normalization": "train_subjects_only_per_fold",
            "model_selection": "best_val_acc",
            "test_usage": "report_only_after_selection",
            "metrics": ["acc", "balanced_accuracy", "macro_f1", "auroc"],
            "loss_weighting": args.loss_weighting,
        },
        "seq_len": args.seq_len,
        "stride": args.stride,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "val_ratio": args.val_ratio,
    }
    with open(save_name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n================ FINAL ================\n")
    print(
        f"test_acc={test_summary['acc']['mean']:.4f}±{test_summary['acc']['std']:.4f} "
        f"test_bal_acc={test_summary['bal_acc']['mean']:.4f}±{test_summary['bal_acc']['std']:.4f} "
        f"test_macro_f1={test_summary['macro_f1']['mean']:.4f}±{test_summary['macro_f1']['std']:.4f} "
        f"test_auroc={test_summary['auroc']['mean']:.4f}±{test_summary['auroc']['std']:.4f}"
    )
    print(f"val_acc={val_summary['acc']['mean']:.4f}±{val_summary['acc']['std']:.4f}")
    print("Saved:", save_name)


if __name__ == "__main__":
    main()
