import argparse
import copy
import json
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch
import torch.optim as optim
from scipy.stats import zscore
from torch import nn
from torch.utils.data import DataLoader, Dataset

from EmT import EmT
from seed_family_trainer import (
    DATASET_REGISTRY,
    compute_multiclass_metrics,
    load_seed_family_feature_file,
    make_sequences,
    summarize_metric,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def preprocess_subject(load_path: str, dataset_name: str, seq_len: int, stride: int, transpose=True):
    data, label = load_seed_family_feature_file(load_path, dataset_name=dataset_name, transpose=transpose)
    num_chan = data.shape[1] if data.ndim == 3 else DATASET_REGISTRY[dataset_name]["default_num_chan"]
    data = data.reshape(data.shape[0], -1)
    data = zscore(data, axis=0)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    data = data.reshape(data.shape[0], num_chan, -1)
    data, label = make_sequences(data, label, seq_len=seq_len, stride=stride)
    if data is None:
        return None, None
    return data.astype(np.float32), label.astype(np.int64)


class EEGSeqDataset(Dataset):
    def __init__(self, features, labels):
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


@torch.no_grad()
def evaluate(loader, model, num_class: int):
    model.eval()
    y_true_all, y_pred_all, y_prob_all = [], [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        prob = torch.softmax(logits, dim=1)
        y_true_all.append(y.detach().cpu().numpy())
        y_pred_all.append(pred.detach().cpu().numpy())
        y_prob_all.append(prob.detach().cpu().numpy())

    if not y_true_all:
        return {"acc": 0.0, "bal_acc": 0.0, "macro_f1": 0.0, "auroc": float("nan")}
    return compute_multiclass_metrics(
        np.concatenate(y_true_all, axis=0),
        np.concatenate(y_pred_all, axis=0),
        np.concatenate(y_prob_all, axis=0),
        num_class=num_class,
    )


def train_one_fold(train_loader, val_loader, test_loader, model, num_class: int,
                   epochs: int, lr: float, weight_decay: float, patience: int):
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_acc = -1.0
    best_val_metrics = None
    best_state = None
    bad = 0
    history = []

    for ep in range(epochs):
        model.train()
        total_loss, total, correct = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = y.numel()
            total += bs
            total_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = total_loss / total if total else 0.0
        train_acc = correct / total if total else 0.0
        val_metrics = evaluate(val_loader, model, num_class=num_class)
        val_acc = val_metrics["acc"]
        scheduler.step(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1

        history.append({
            "epoch": ep,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_acc": float(val_metrics["acc"]),
            "val_bal_acc": float(val_metrics["bal_acc"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_auroc": float(val_metrics["auroc"]),
            "selection_metric": "acc",
        })

        print(
            f"[Epoch {ep:03d}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_acc={val_metrics['acc']:.4f} val_bal_acc={val_metrics['bal_acc']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} val_auroc={val_metrics['auroc']:.4f} "
            f"best_val_acc={best_val_acc:.4f} bad={bad}"
        )

        if bad >= patience:
            print(f"[Early Stop] epoch={ep:03d}, patience={patience}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(test_loader, model, num_class=num_class)
    return test_metrics, best_val_metrics, history


def run_loso_session(dataset_name: str, session: str, base_dir: str, seq_len: int, stride: int,
                     epochs: int, seed_base: int, batch_size: int, lr: float,
                     weight_decay: float, fixed_arch: Dict[str, Any], patience: int,
                     val_ratio: float, max_subjects=None, transpose=True,
                     train_shuffle=True):
    dir_path = os.path.join(base_dir, session)
    file_list = sorted(os.listdir(dir_path))
    if max_subjects is not None:
        file_list = file_list[:max_subjects]

    test_metrics_all, val_metrics_all, fold_histories, split_records = [], [], [], []
    num_class = DATASET_REGISTRY[dataset_name]["num_class"]

    for sub_i, test_name in enumerate(file_list):
        set_seed(seed_base + sub_i)
        x_te, y_te = preprocess_subject(
            os.path.join(dir_path, test_name),
            dataset_name=dataset_name,
            seq_len=seq_len,
            stride=stride,
            transpose=transpose,
        )
        if x_te is None:
            continue

        train_candidates = [f for f in file_list if f != test_name]
        rng = random.Random(seed_base + sub_i + 10000)
        rng.shuffle(train_candidates)
        n_val = max(1, int(round(len(train_candidates) * val_ratio)))
        n_val = min(n_val, len(train_candidates) - 1)
        val_names = sorted(train_candidates[:n_val])
        train_names = sorted(train_candidates[n_val:])

        def load_subjects(names):
            xs, ys = [], []
            for name in names:
                x, y = preprocess_subject(
                    os.path.join(dir_path, name),
                    dataset_name=dataset_name,
                    seq_len=seq_len,
                    stride=stride,
                    transpose=transpose,
                )
                if x is not None:
                    xs.append(x)
                    ys.append(y)
            if not xs:
                return None, None
            return np.concatenate(xs, 0), np.concatenate(ys, 0)

        x_tr, y_tr = load_subjects(train_names)
        x_val, y_val = load_subjects(val_names)
        if x_tr is None or x_val is None:
            continue

        tr_loader = make_loader(x_tr, y_tr, batch_size=batch_size, shuffle=train_shuffle)
        val_loader = make_loader(x_val, y_val, batch_size=batch_size, shuffle=False)
        te_loader = make_loader(x_te, y_te, batch_size=batch_size, shuffle=False)

        model = build_model(
            num_chan=x_tr.shape[2],
            num_feat=x_tr.shape[3],
            num_class=num_class,
            fixed_arch=fixed_arch,
        )

        print(f"\n[Fold {sub_i:02d}] test_subject={test_name}")
        print(f"train_subjects={train_names}")
        print(f"val_subjects={val_names}")
        test_metrics, val_metrics, history = train_one_fold(
            tr_loader,
            val_loader,
            te_loader,
            model=model,
            num_class=num_class,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
        )
        test_metrics_all.append(test_metrics)
        val_metrics_all.append(val_metrics)
        fold_histories.append(history)
        split_records.append({
            "fold": sub_i,
            "test_subject": test_name,
            "train_subjects": train_names,
            "val_subjects": val_names,
            "test_metrics": test_metrics,
            "best_val_acc": float(val_metrics["acc"]),
        })

        print(
            f"[Fold {sub_i:02d}] best_val_acc={val_metrics['acc']:.4f} "
            f"test_acc={test_metrics['acc']:.4f} "
            f"test_bal_acc={test_metrics['bal_acc']:.4f} "
            f"test_macro_f1={test_metrics['macro_f1']:.4f} "
            f"test_auroc={test_metrics['auroc']:.4f}"
        )

    test_summary = {
        "acc": summarize_metric(test_metrics_all, "acc"),
        "bal_acc": summarize_metric(test_metrics_all, "bal_acc"),
        "macro_f1": summarize_metric(test_metrics_all, "macro_f1"),
        "auroc": summarize_metric(test_metrics_all, "auroc"),
    }
    val_summary = {
        "acc": summarize_metric(val_metrics_all, "acc"),
        "bal_acc": summarize_metric(val_metrics_all, "bal_acc"),
        "macro_f1": summarize_metric(val_metrics_all, "macro_f1"),
        "auroc": summarize_metric(val_metrics_all, "auroc"),
    }
    return test_summary, val_summary, test_metrics_all, fold_histories, split_records


def main():
    parser = argparse.ArgumentParser(description="SEED-family Original EmT legacy-protocol trainer.")
    parser.add_argument("--dataset", type=str, required=True, choices=list(DATASET_REGISTRY.keys()))
    parser.add_argument("--base_dir", type=str, required=True)
    parser.add_argument("--sessions", type=str, nargs="*", default=None)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--max_subjects", type=int, default=None)
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false")
    parser.set_defaults(train_shuffle=True)
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--save_name", type=str, default=None)
    args = parser.parse_args()

    set_runtime_device(args.cuda_device)
    set_seed(args.seed_base)
    dataset_name = args.dataset
    sessions = args.sessions if args.sessions is not None else DATASET_REGISTRY[dataset_name]["sessions"]
    fixed_arch = dict(K=2, num_head=8, dim_head=16, hidden_graph=32, dropout=0.25,
                      encoder_type="Cheby", transpose=True)

    results = {
        "dataset": dataset_name,
        "model": "Original_EmT",
        "fixed_arch": fixed_arch,
        "protocol": {
            "split": "subject_level_LOSO",
            "normalization": "subjectwise_zscore_before_sequence_legacy",
            "model_selection": "best_val_acc",
            "test_usage": "report_only_after_val_selection",
            "reported_metrics": ["acc", "balanced_accuracy", "macro_f1", "macro_ovr_auroc"],
        },
        "sessions": {},
    }

    for sess in sessions:
        print(f"\n\n#################### {dataset_name} Session {sess} | Original EmT Legacy Protocol ####################")
        test_summary, val_summary, fold_metrics, histories, splits = run_loso_session(
            dataset_name=dataset_name,
            session=sess,
            base_dir=args.base_dir,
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
            transpose=fixed_arch["transpose"],
            train_shuffle=args.train_shuffle,
        )
        results["sessions"][sess] = {
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": fold_metrics,
            "fold_histories": histories,
            "fold_splits": splits,
        }
        print(
            f"[Session {sess}] test_acc={test_summary['acc']['mean']:.4f}±{test_summary['acc']['std']:.4f} "
            f"test_bal_acc={test_summary['bal_acc']['mean']:.4f}±{test_summary['bal_acc']['std']:.4f} "
            f"test_macro_f1={test_summary['macro_f1']['mean']:.4f}±{test_summary['macro_f1']['std']:.4f} "
            f"test_auroc={test_summary['auroc']['mean']:.4f}±{test_summary['auroc']['std']:.4f}"
        )

    save_name = args.save_name or f"{dataset_name}_original_emt_legacy_seq{args.seq_len}_stride{args.stride}.json"
    with open(save_name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved:", save_name)


if __name__ == "__main__":
    main()
