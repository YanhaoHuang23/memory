import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import json
import copy
import random
import argparse
import re
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import Dataset, DataLoader

from EmT_online_memory import EmT_OnlineTokenMemory
from loss_utils import make_cross_entropy_loss


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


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


def make_sequences_by_trial(
    features: np.ndarray,
    labels: np.ndarray,
    trial_ids: np.ndarray,
    seq_len: int = 10,
    stride: int = 5,
):
    xs, ys = [], []

    for tid in np.unique(trial_ids):
        mask = trial_ids == tid
        x_trial = features[mask]
        y_trial = labels[mask]

        N = x_trial.shape[0]
        if N < seq_len:
            continue

        for start in range(0, N - seq_len + 1, stride):
            end = start + seq_len
            x_seg = x_trial[start:end]
            y_seg = y_trial[start:end]

            if np.all(y_seg == y_seg[0]):
                xs.append(x_seg)
                ys.append(y_seg[0])

    if len(xs) == 0:
        return None, None

    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


def preprocess_subject_npz(npz_path: str, seq_len: int, stride: int):
    x, y, trial_ids = load_subject_npz(npz_path)
    return make_sequences_by_trial(x, y, trial_ids, seq_len=seq_len, stride=stride)


class EEGSeqDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, subject_ids: np.ndarray = None):
        self.features = features
        self.labels = labels
        if subject_ids is None:
            subject_ids = np.full((len(labels),), -1, dtype=np.int64)
        self.subject_ids = subject_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.features[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.subject_ids[idx], dtype=torch.long),
        )


def make_loader(x, y, batch_size: int, shuffle: bool, subject_ids=None):
    ds = EEGSeqDataset(x, y, subject_ids=subject_ids)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


def compute_normalization_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flat = x.reshape(-1, x.shape[2], x.shape[3])  # [N*S, C, F]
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


def summarize_metric(items: List[Dict[str, float]], key: str) -> Dict[str, float]:
    values = np.array([m[key] for m in items], dtype=np.float64)
    return {
        "mean": float(np.nanmean(values)) if values.size else 0.0,
        "std": float(np.nanstd(values)) if values.size else 0.0,
        "all": [float(v) for v in values],
    }


@torch.no_grad()
def evaluate_with_metrics(loader, model, criterion, mem_update=False):
    model.eval()
    running_loss = 0.0
    total = 0
    y_true_all, y_pred_all, y_score_all = [], [], []

    for batch in loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch
        x = x.to(device)
        y = y.to(device)

        logits = model(x, mem_update=mem_update)
        loss = criterion(logits, y)

        pred = logits.argmax(dim=1)
        score = torch.softmax(logits, dim=1)[:, 1]
        bs = y.size(0)

        running_loss += loss.item() * bs
        total += bs
        y_true_all.append(y.detach().cpu().numpy())
        y_pred_all.append(pred.detach().cpu().numpy())
        y_score_all.append(score.detach().cpu().numpy())

    avg_loss = running_loss / total if total > 0 else 0.0
    if total == 0:
        return {"loss": avg_loss, "acc": 0.0, "bal_acc": 0.0, "macro_f1": 0.0, "auroc": float("nan")}

    metrics = compute_binary_metrics(
        np.concatenate(y_true_all, axis=0),
        np.concatenate(y_pred_all, axis=0),
        np.concatenate(y_score_all, axis=0),
    )
    metrics["loss"] = float(avg_loss)
    return metrics


def train_one_fold_online(
    train_loader,
    val_loader,
    model,
    epochs: int,
    lr: float = 3e-4,
    weight_decay: float = 5e-4,
    patience: int = 8,
    loss_weighting: str = "none",
):
    criterion = make_cross_entropy_loss(train_loader, device, loss_weighting)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    # fold 边界 reset
    model.reset_memory()

    best_val_score = -1.0
    best_state = None
    bad_epochs = 0
    history = []

    for ep in range(epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0
        train_correct = 0

        # 注意：online memory 版训练时不 shuffle，更符合“在线写入”
        for batch in train_loader:
            if len(batch) == 3:
                x, y, sid = batch
                sid = sid.to(device)
            else:
                x, y = batch
                sid = None
            x = x.to(device)
            y = y.to(device)

            logits = model(x, mem_update=True, write_labels=y, subject_ids=sid)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            running_loss += loss.item() * bs
            total_samples += bs
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = running_loss / total_samples if total_samples > 0 else 0.0
        train_acc = train_correct / total_samples if total_samples > 0 else 0.0

        # val/test 阶段 frozen memory: read only, no write
        val_metrics = evaluate_with_metrics(val_loader, model, criterion, mem_update=False)
        val_score = val_metrics["acc"]
        scheduler.step(val_score)
        current_lr = optimizer.param_groups[0]["lr"]

        improved = val_score > best_val_score + 1e-6
        if improved:
            best_val_score = val_score
            # state_dict 包含 persistent memory buffers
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
            "selection_metric": "acc",
            "lr": float(current_lr),
        })

        print(
            f"[Epoch {ep:03d}] "
            f"lr={current_lr:.6f} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['acc']:.4f} "
            f"val_bal_acc={val_metrics['bal_acc']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_auroc={val_metrics['auroc']:.4f} "
            f"best_val_acc={best_val_score:.4f} bad_epochs={bad_epochs}"
        )

        if bad_epochs >= patience:
            print(f"[Early Stop] epoch={ep:03d}, patience={patience}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_score, history


def build_model(num_chan: int, num_feat: int, num_class: int, fixed_arch: Dict[str, Any]):
    model = EmT_OnlineTokenMemory(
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

        mem_size=fixed_arch["mem_size"],
        mem_lam=fixed_arch["mem_lam"],
        mem_write_tau=fixed_arch["mem_write_tau"],
        mem_p_ratio=fixed_arch["mem_p_ratio"],
        mem_topk=fixed_arch["mem_topk"],
        mem_temperature=fixed_arch["mem_temperature"],
        read_sim_tau=fixed_arch["read_sim_tau"],
        importance_mode=fixed_arch["importance_mode"],
        importance_norm=fixed_arch.get("importance_norm", "batch"),
        imp_alpha=fixed_arch["imp_alpha"],
        write_max_per_step=fixed_arch["write_max_per_step"],
        class_balanced_mem=fixed_arch.get("class_balanced_mem", True),
        subject_balanced_mem=fixed_arch.get("subject_balanced_mem", True),
        site_balanced_mem=fixed_arch.get("site_balanced_mem", False),
        balance_strength=fixed_arch.get("balance_strength", 0.05),
        transition_write=fixed_arch.get("transition_write", False),
        transition_ema_alpha=fixed_arch.get("transition_ema_alpha", 0.3),

        mem_update=True,
    ).to(device)
    return model


def apply_memory_profile(fixed_arch: Dict[str, Any], profile: str) -> Dict[str, Any]:
    cfg = fixed_arch.copy()
    if profile == "legacy":
        cfg.update(
            importance_norm="raw",
            class_balanced_mem=False,
            subject_balanced_mem=False,
            site_balanced_mem=False,
            balance_strength=0.0,
            transition_write=False,
        )
    elif profile == "label_balanced":
        cfg.update(
            importance_norm="batch",
            class_balanced_mem=True,
            subject_balanced_mem=False,
            site_balanced_mem=False,
            balance_strength=0.05,
            transition_write=False,
        )
    elif profile == "balanced":
        cfg.update(
            importance_norm="batch",
            class_balanced_mem=True,
            subject_balanced_mem=True,
            site_balanced_mem=False,
            balance_strength=0.05,
            transition_write=False,
        )
    else:
        raise ValueError(f"Unknown memory_profile: {profile}")
    cfg["memory_profile"] = profile
    return cfg


def split_train_val_by_subject_fixed(
    train_files: List[str],
    val_ratio: float = 0.2,
    split_seed: int = 1234,
) -> Tuple[List[str], List[str]]:
    n_train = len(train_files)
    n_val = max(1, int(round(n_train * val_ratio)))

    shuffled = train_files.copy()
    rng = random.Random(split_seed)
    rng.shuffle(shuffled)

    val_files = shuffled[:n_val]
    train_only_files = shuffled[n_val:]

    if len(train_only_files) == 0:
        train_only_files = val_files[:1]
        val_files = shuffled[1:]
        if len(val_files) == 0:
            val_files = train_only_files.copy()

    return sorted(train_only_files), sorted(val_files)


def collect_data_from_files(
    data_dir: str,
    file_list: List[str],
    seq_len: int,
    stride: int,
):
    xs, ys, sids = [], [], []

    for f in file_list:
        x, y = preprocess_subject_npz(
            os.path.join(data_dir, f),
            seq_len=seq_len,
            stride=stride,
        )
        if x is None:
            continue
        xs.append(x)
        ys.append(y)
        m = re.search(r"subject_(\d+)", f.lower())
        sid = int(m.group(1)) if m is not None else -1
        sids.append(np.full((len(y),), sid, dtype=np.int64))

    if len(xs) == 0:
        return None, None, None

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(sids, axis=0)


def run_loso_online(
    data_dir: str,
    seq_len: int,
    stride: int,
    epochs: int,
    seed_base: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    fixed_arch: Dict[str, Any],
    patience: int = 8,
    val_ratio: float = 0.2,
    max_subjects=None,
    verbose=False,
    train_shuffle=True,
    loss_weighting: str = "none",
):
    files = sorted(
        [f for f in os.listdir(data_dir) if f.startswith("subject_") and f.endswith(".npz")]
    )
    if max_subjects is not None:
        files = files[:max_subjects]

    test_metrics_all = []
    val_acc_all = []
    fold_histories = []
    split_records = []

    for i, test_file in enumerate(files):
        set_seed(seed_base + i)

        x_te, y_te = preprocess_subject_npz(
            os.path.join(data_dir, test_file),
            seq_len=seq_len,
            stride=stride,
        )
        if x_te is None:
            continue

        candidate_train_files = [f for f in files if f != test_file]
        train_files, val_files = split_train_val_by_subject_fixed(
            candidate_train_files,
            val_ratio=val_ratio,
            split_seed=10000 + i,
        )

        x_tr, y_tr, sid_tr = collect_data_from_files(
            data_dir, train_files, seq_len=seq_len, stride=stride
        )
        x_val, y_val, sid_val = collect_data_from_files(
            data_dir, val_files, seq_len=seq_len, stride=stride
        )

        if x_tr is None or x_val is None:
            print(f"[Fold {i:02d}] skipped because train/val split produced empty data.")
            continue

        mean, std = compute_normalization_stats(x_tr)
        x_tr = apply_normalization(x_tr, mean, std)
        x_val = apply_normalization(x_val, mean, std)
        x_te = apply_normalization(x_te, mean, std)

        # For online memory, train_shuffle=False is an important ablation.
        sid_te = np.full((len(y_te),), -1, dtype=np.int64)
        tr_loader = make_loader(x_tr, y_tr, batch_size=batch_size, shuffle=train_shuffle, subject_ids=sid_tr)
        val_loader = make_loader(x_val, y_val, batch_size=batch_size, shuffle=False, subject_ids=sid_val)
        te_loader = make_loader(x_te, y_te, batch_size=batch_size, shuffle=False, subject_ids=sid_te)

        num_chan = x_tr.shape[2]
        num_feat = x_tr.shape[3]
        num_class = 2

        model = build_model(
            num_chan=num_chan,
            num_feat=num_feat,
            num_class=num_class,
            fixed_arch=fixed_arch,
        )

        if verbose:
            print(f"\n[Fold {i:02d}] test_subject={test_file}")
            print(f"train_subjects={train_files}")
            print(f"val_subjects={val_files}")
            print(
                f"train={x_tr.shape} val={x_val.shape} test={x_te.shape} "
                f"num_chan={num_chan} num_feat={num_feat}"
            )

        model, best_val_acc, history = train_one_fold_online(
            tr_loader,
            val_loader,
            model,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            loss_weighting=loss_weighting,
        )

        test_criterion = nn.CrossEntropyLoss().to(device)
        test_metrics = evaluate_with_metrics(te_loader, model, test_criterion, mem_update=False)

        val_acc_all.append(best_val_acc)
        test_metrics_all.append(test_metrics)
        fold_histories.append(history)
        split_records.append({
            "fold": i,
            "test_subject": test_file,
            "train_subjects": train_files,
            "val_subjects": val_files,
            "best_val_acc": float(best_val_acc),
            "test_metrics": test_metrics,
        })

        print(
            f"[Fold {i:02d}] test_subject={test_file} "
            f"best_val_acc={best_val_acc:.4f} "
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
    val_acc = np.array(val_acc_all, dtype=np.float64)
    val_summary = {
        "acc": {
            "mean": float(np.mean(val_acc)) if val_acc.size else 0.0,
            "std": float(np.std(val_acc)) if val_acc.size else 0.0,
            "all": [float(v) for v in val_acc],
        }
    }

    return test_summary, val_summary, test_metrics_all, fold_histories, split_records


def main():
    parser = argparse.ArgumentParser(description="DEAP LOSO EmT + Online Token Memory trainer")
    parser.add_argument("--data_dir", type=str, default="data/DEAP/arousal/")
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--max_subjects", type=int, default=None)
    parser.add_argument("--save_name", type=str, default=None)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--memory_profile", type=str, default="label_balanced",
                        choices=["legacy", "label_balanced", "balanced"])
    parser.add_argument("--loss_weighting", type=str, default="none", choices=["none", "balanced"])
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false")
    parser.set_defaults(train_shuffle=True)
    args = parser.parse_args()

    set_seed(args.seed_base)

    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("torch.cuda.device_count() =", torch.cuda.device_count())
    print("device =", device)
    if torch.cuda.is_available():
        print("current_device =", torch.cuda.current_device())
        print("device_name =", torch.cuda.get_device_name(0))

    fixed_arch = dict(
        # backbone
        K=2,
        num_head=8,
        dim_head=16,
        hidden_graph=32,
        dropout=0.25,
        encoder_type="Cheby",

        # online memory
        mem_size=32,
        mem_lam=0.6,
        mem_write_tau=0.25,
        mem_p_ratio=0.25,
        mem_topk=8,
        mem_temperature=1.0,
        read_sim_tau=0.30,
        importance_mode="delta",
        importance_norm="batch",
        imp_alpha=1.0,
        write_max_per_step=1,
        class_balanced_mem=True,
        subject_balanced_mem=False,
        site_balanced_mem=False,
        balance_strength=0.05,
        transition_write=False,
        transition_ema_alpha=0.3,
    )
    fixed_arch = apply_memory_profile(fixed_arch, args.memory_profile)

    test_summary, val_summary, test_metrics_all, fold_histories, split_records = run_loso_online(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        stride=args.stride,
        epochs=args.epochs,
        seed_base=args.seed_base,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        fixed_arch=fixed_arch,
        patience=args.patience,
        val_ratio=args.val_ratio,
        max_subjects=args.max_subjects,
        verbose=True,
        train_shuffle=args.train_shuffle,
        loss_weighting=args.loss_weighting,
    )

    results = {
        "fixed_arch": fixed_arch,
        "selection_metric": "validation_acc",
        "test_metrics": test_summary,
        "val_metrics": val_summary,
        "fold_test_metrics": test_metrics_all,
        "seq_len": args.seq_len,
        "stride": args.stride,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "val_ratio": args.val_ratio,
        "memory_profile": args.memory_profile,
        "fold_splits": split_records,
        "fold_histories": fold_histories,
        "protocol": {
            "train_mem_update": True,
            "val_mem_update": False,
            "test_mem_update": False,
            "metrics": ["balanced_accuracy", "macro_f1", "auroc"],
            "selection_metric": "validation_acc",
            "memory_reset": "fold_boundary_only",
            "train_shuffle": bool(args.train_shuffle),
            "loss_weighting": args.loss_weighting,
        },
    }

    save_name = args.save_name or f"DEAP_arousal_EmT_online_memory_seq{args.seq_len}_stride{args.stride}.json"
    with open(save_name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n================ FINAL ================\n")
    print(
        f"test_acc={test_summary['acc']['mean']:.4f}±{test_summary['acc']['std']:.4f} "
        f"test_bal_acc={test_summary['bal_acc']['mean']:.4f}±{test_summary['bal_acc']['std']:.4f} "
        f"test_macro_f1={test_summary['macro_f1']['mean']:.4f}±{test_summary['macro_f1']['std']:.4f} "
        f"test_auroc={test_summary['auroc']['mean']:.4f}±{test_summary['auroc']['std']:.4f}"
    )
    print(
        f"val_acc={val_summary['acc']['mean']:.4f}±{val_summary['acc']['std']:.4f}"
    )
    print("Saved:", save_name)


if __name__ == "__main__":
    main()
