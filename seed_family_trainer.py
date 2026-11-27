# seed_family_trainer.py
# Single-model trainer for EmT_OnlineTokenMemory on SEED-family datasets.
#
# Supported datasets:
#   - SEED
#   - SEED_IV
#   - SEED_V
#   - SEED_VII
#
# Usage example:
#   python seed_family_trainer.py \
#       --dataset SEED \
#       --base_dir data/SEED/DE
#
# Notes:
# 1) This script uses a strict scientific protocol:
#       - two-stage search
#       - train-online / val-frozen / test-frozen
#       - validation Macro-F1 used for model and hyperparameter selection
#       - test accuracy is reported only after selection
# 2) You only choose the dataset. The model is always EmT_OnlineTokenMemory.
# 3) If some SEED-family dataset uses different .mat keys, edit DATASET_REGISTRY below.

import os
import json
import math
import copy
import random
import itertools
import argparse
from typing import Dict, Any, List

import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, Dataset
from scipy import io as scio

from EmT_online_memory import EmT_OnlineTokenMemory


# =========================================================
# Dataset registry
# =========================================================
DATASET_REGISTRY = {
    "SEED": {
        "num_class": 3,
        "sessions": ["1", "2", "3"],
        "feature_key_candidates": ["DE", "de_LDS", "de"],
        "label_key_candidates": ["labelAll", "label"],
        "default_num_chan": 62,
    },
    "SEED_IV": {
        "num_class": 4,
        "sessions": ["1", "2", "3"],
        "feature_key_candidates": ["DE", "de_LDS", "de"],
        "label_key_candidates": ["labelAll", "label"],
        "default_num_chan": 62,
    },
    "SEED_V": {
        "num_class": 5,
        "sessions": ["1", "2", "3"],
        "feature_key_candidates": ["DE", "de_LDS", "de"],
        "label_key_candidates": ["labelAll", "label"],
        "default_num_chan": 62,
    },
    "SEED_VII": {
        "num_class": 7,
        "sessions": ["1", "2", "3","4"],
        "feature_key_candidates": ["DE", "de_LDS", "de"],
        "label_key_candidates": ["labelAll", "label"],
        "default_num_chan": 62,
    },
}


# =========================================================
# Reproducibility
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# Device
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# Augmentation / dataset utils
# =========================================================
def scale_frequency_bands_torch(features, scale_range=(0.9, 1.1)):
    num_bands = features.size(-1)
    scale_factors = torch.empty(num_bands, device=features.device).uniform_(scale_range[0], scale_range[1])
    return features * scale_factors


def add_periodic_perturbation_torch(features, frequency=2.0, amplitude=0.05):
    num_bands = features.size(-1)
    t = torch.linspace(0, 2 * math.pi, steps=num_bands, device=features.device)
    sinusoid = amplitude * torch.sin(frequency * t)
    return features + sinusoid


def make_sequences(features, labels, seq_len=20, stride=5):
    """
    features: (N,C,F)
    labels:   (N,)
    return:
      x_seq: (M,seq_len,C,F)
      y_seq: (M,)
    """
    assert features.shape[0] == labels.shape[0]
    xs, ys = [], []
    N, C, F = features.shape

    for start in range(0, N - seq_len + 1, stride):
        end = start + seq_len
        x_seg = features[start:end]
        y_seg = labels[start:end]
        # only keep windows with consistent labels
        if np.all(y_seg == y_seg[0]):
            xs.append(x_seg)
            ys.append(y_seg[0])

    if len(xs) == 0:
        return None, None

    return np.stack(xs, axis=0), np.array(ys)


class EEGSeqDataset(Dataset):
    def __init__(self, features, labels, subject_ids=None, augment=False):
        self.features = features
        self.labels = labels
        if subject_ids is None:
            subject_ids = torch.full((len(labels),), -1, dtype=torch.long)
        self.subject_ids = subject_ids
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.features[idx]  # (S,C,F)
        y = self.labels[idx]
        sid = self.subject_ids[idx]
        if self.augment:
            x = scale_frequency_bands_torch(x)
            x = add_periodic_perturbation_torch(x)
        return x.float(), y.long(), sid.long()


def load_dataloader(data_train, data_test, label_train, label_test,
                    sid_train=None, sid_test=None,
                    augment=False, batch_size=64, train_shuffle=True):
    train_dataset = EEGSeqDataset(data_train, label_train, subject_ids=sid_train, augment=augment)
    test_dataset = EEGSeqDataset(data_test, label_test, subject_ids=sid_test, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=0,
        drop_last=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )
    return train_loader, test_loader


# =========================================================
# Generic SEED-family loading
# =========================================================
def _find_first_key(data_dict: Dict[str, Any], candidates: List[str]) -> str:
    for k in candidates:
        if k in data_dict:
            return k
    raise KeyError(f"None of the keys {candidates} were found. Available keys: {list(data_dict.keys())}")


def load_seed_family_feature_file(load_path: str, dataset_name: str, transpose=True):
    cfg = DATASET_REGISTRY[dataset_name]
    data = scio.loadmat(load_path)

    feature_key = _find_first_key(data, cfg["feature_key_candidates"])
    label_key = _find_first_key(data, cfg["label_key_candidates"])

    feat = data[feature_key]
    label = data[label_key].flatten()

    # map negative labels if needed
    if label.min() < 0:
        label = label - label.min()

    if feat.ndim != 3:
        raise ValueError(
            f"[{dataset_name}] Expected 3D feature tensor, got shape={feat.shape} from {load_path}"
        )

    # Robust axis detection based on label length to avoid wrong unconditional transpose.
    # Rule:
    #   - feat.shape[0] == len(label): already (N,C,F)
    #   - feat.shape[1] == len(label): (C,N,F) -> (N,C,F)
    #   - otherwise: raise explicit error
    n_label = int(label.shape[0])
    if feat.shape[0] == n_label:
        pass
    elif feat.shape[1] == n_label:
        feat = np.transpose(feat, [1, 0, 2])
    else:
        raise ValueError(
            f"[{dataset_name}] Cannot align feature and label length: "
            f"feature_shape={feat.shape}, label_len={n_label}, file={load_path}"
        )

    return feat, label


def preprocess_subject(load_path: str, dataset_name: str, seq_len: int, stride: int, transpose=True):
    data, label = load_seed_family_feature_file(load_path, dataset_name=dataset_name, transpose=transpose)

    data, label = make_sequences(data, label, seq_len=seq_len, stride=stride)
    if data is not None:
        data = data.astype(np.float32)
        label = label.astype(np.int64)
    return data, label


def compute_normalization_stats(x: np.ndarray):
    flat = x.reshape(-1, x.shape[2], x.shape[3])
    mean = flat.mean(axis=0, keepdims=True).astype(np.float32)
    std = flat.std(axis=0, keepdims=True).astype(np.float32) + 1e-8
    return mean, std


def apply_normalization(x: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return ((x - mean[None, ...]) / std[None, ...]).astype(np.float32)


def binary_auroc(y_true_binary: np.ndarray, y_score: np.ndarray) -> float:
    y_true_binary = np.asarray(y_true_binary).astype(np.int64)
    y_score = np.asarray(y_score).astype(np.float64)
    n_pos = int((y_true_binary == 1).sum())
    n_neg = int((y_true_binary == 0).sum())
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

    rank_sum_pos = ranks[y_true_binary == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                               y_prob: np.ndarray, num_class: int) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0

    recalls, f1s, aucs = [], [], []
    for c in range(num_class):
        tp = float(((y_pred == c) & (y_true == c)).sum())
        fp = float(((y_pred == c) & (y_true != c)).sum())
        fn = float(((y_pred != c) & (y_true == c)).sum())
        support = float((y_true == c).sum())
        recall = tp / support if support > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        recalls.append(recall)
        f1s.append(f1)

        y_binary = (y_true == c).astype(np.int64)
        aucs.append(binary_auroc(y_binary, y_prob[:, c]))

    return {
        "acc": acc,
        "bal_acc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "auroc": float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan"),
    }


def summarize_metric(items: List[Dict[str, float]], key: str) -> Dict[str, Any]:
    values = np.array([m[key] for m in items], dtype=np.float64)
    return {
        "mean": float(np.nanmean(values)) if values.size else 0.0,
        "std": float(np.nanstd(values)) if values.size else 0.0,
        "all": [float(v) for v in values],
    }


# =========================================================
# Model builder
# =========================================================
def build_model(num_chan: int, num_feat: int, num_class: int,
                fixed_arch: Dict[str, Any], model_cfg: Dict[str, Any] = None):
    model_cfg = model_cfg or {}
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
        **model_cfg,
    ).to(device)
    return model


# =========================================================
# Train / Eval
# =========================================================
@torch.no_grad()
def evaluate(loader, model, num_class: int):
    """
    test-frozen protocol:
      - read training-accumulated memory
      - do not update memory at test time
    """
    model.eval()
    y_true_all, y_pred_all, y_prob_all = [], [], []

    for batch in loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch
        x = x.to(device)
        y = y.to(device)

        logits = model(x, mem_update=False)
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
                   epochs, lr=1e-3, weight_decay=1e-4, patience=8):
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_score = 0.0
    best_val_metrics = None
    best_state = None
    bad = 0

    for ep in range(epochs):
        model.train()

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

        val_metrics = evaluate(loader=val_loader, model=model, num_class=num_class)
        val_score = val_metrics["macro_f1"]
        scheduler.step(val_score)

        if val_score >= best_val_score:
            best_val_score = val_score
            best_val_metrics = val_metrics
            bad = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1

        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(loader=test_loader, model=model, num_class=num_class)
    return test_metrics, best_val_metrics


def train_one_fold_no_val(
    train_loader,
    test_loader,
    model,
    num_class: int,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
):
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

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

            bs = y.numel()
            total += bs
            total_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = total_loss / total if total else 0.0
        train_acc = correct / total if total else 0.0
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"[Epoch {ep:03d}] "
            f"lr={current_lr:.6f} train_loss={train_loss:.4f} train_acc={train_acc:.4f} (no_val)"
        )

    test_metrics = evaluate(loader=test_loader, model=model, num_class=num_class)
    return test_metrics, None


# =========================================================
# LOSO
# =========================================================
def run_loso_session(
    dataset_name: str,
    session: str,
    base_dir: str,
    seq_len: int,
    stride: int,
    epochs: int,
    augment: bool,
    seed_base: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    fixed_arch: Dict[str, Any],
    model_cfg: Dict[str, Any] = None,
    patience: int = 8,
    val_ratio: float = 0.15,
    no_val: bool = False,
    fixed_epochs: int = 50,
    max_subjects=None,
    transpose=True,
    verbose=False,
    train_shuffle=True,
):
    dir_path = os.path.join(base_dir, session)
    file_list = sorted(os.listdir(dir_path))
    if max_subjects is not None:
        file_list = file_list[:max_subjects]
    sub_num = len(file_list)

    test_metrics_all = []
    val_metrics_all = []

    for sub_i in range(sub_num):
        set_seed(seed_base + sub_i)

        # test subject
        te_path = os.path.join(dir_path, file_list[sub_i])
        x_te, y_te = preprocess_subject(te_path, dataset_name=dataset_name, seq_len=seq_len, stride=stride, transpose=transpose)
        if x_te is None:
            continue
        sid_te = np.full((len(y_te),), sub_i, dtype=np.int64)

        # remaining subjects -> train (+ val when enabled)
        tr_names = [f for j, f in enumerate(file_list) if j != sub_i]
        if no_val:
            train_names = sorted(tr_names)
            val_names = []
        else:
            rng = random.Random(seed_base + sub_i + 10000)
            rng.shuffle(tr_names)
            n_val = max(1, int(round(len(tr_names) * val_ratio)))
            n_val = min(n_val, len(tr_names) - 1)
            val_names = sorted(tr_names[:n_val])
            train_names = sorted(tr_names[n_val:])

        def _load_subjects(names):
            xs, ys, sids = [], [], []
            for nm in names:
                p = os.path.join(dir_path, nm)
                x, y = preprocess_subject(p, dataset_name=dataset_name, seq_len=seq_len, stride=stride, transpose=transpose)
                if x is not None:
                    xs.append(x)
                    ys.append(y)
                    sids.append(np.full((len(y),), file_list.index(nm), dtype=np.int64))
            if not xs:
                return None, None, None
            return np.concatenate(xs, 0), np.concatenate(ys, 0), np.concatenate(sids, 0)

        x_tr, y_tr, sid_tr = _load_subjects(train_names)
        if no_val:
            x_val, y_val, sid_val = None, None, None
        else:
            x_val, y_val, sid_val = _load_subjects(val_names)
        if x_tr is None or (not no_val and x_val is None):
            continue

        mean, std = compute_normalization_stats(x_tr)
        x_tr = apply_normalization(x_tr, mean, std)
        if not no_val:
            x_val = apply_normalization(x_val, mean, std)
        x_te = apply_normalization(x_te, mean, std)

        x_tr = torch.tensor(x_tr, dtype=torch.float32)
        y_tr = torch.tensor(y_tr, dtype=torch.long)
        sid_tr = torch.tensor(sid_tr, dtype=torch.long)
        if not no_val:
            x_val = torch.tensor(x_val, dtype=torch.float32)
            y_val = torch.tensor(y_val, dtype=torch.long)
            sid_val = torch.tensor(sid_val, dtype=torch.long)
        x_te = torch.tensor(x_te, dtype=torch.float32)
        y_te = torch.tensor(y_te, dtype=torch.long)
        sid_te = torch.tensor(sid_te, dtype=torch.long)

        tr_loader, te_loader = load_dataloader(
            x_tr, x_te, y_tr, y_te,
            sid_train=sid_tr,
            sid_test=sid_te,
            augment=augment,
            batch_size=batch_size,
            train_shuffle=train_shuffle
        )
        val_loader = None
        if not no_val:
            val_dataset = EEGSeqDataset(x_val, y_val, subject_ids=sid_val, augment=False)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        num_chan = x_tr.shape[2]
        num_feat = x_tr.shape[3]
        num_class = DATASET_REGISTRY[dataset_name]["num_class"]

        model = build_model(
            num_chan=num_chan,
            num_feat=num_feat,
            num_class=num_class,
            fixed_arch=fixed_arch,
            model_cfg=model_cfg,
        )

        model.reset_memory()

        if verbose and sub_i == 0:
            if no_val:
                print(
                    f"[Fold0] dataset={dataset_name} model_cfg={model_cfg} "
                    f"train_shuffle={train_shuffle} no_val=True fixed_epochs={fixed_epochs}"
                )
            else:
                print(f"[Fold0] dataset={dataset_name} model_cfg={model_cfg} train_shuffle={train_shuffle}")

        if no_val:
            test_metrics, best_val_metrics = train_one_fold_no_val(
                tr_loader,
                te_loader,
                model=model,
                num_class=num_class,
                epochs=fixed_epochs,
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            test_metrics, best_val_metrics = train_one_fold(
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
        if best_val_metrics is not None:
            val_metrics_all.append(best_val_metrics)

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
    } if val_metrics_all else None

    return test_summary, val_summary, test_metrics_all, val_metrics_all


# =========================================================
# Search space
# =========================================================
def get_default_search_space() -> Dict[str, List[Any]]:
    return {
        "mem_size": [32, 64],
        "mem_lam": [0.4, 0.6],
        "mem_write_tau": [0.20, 0.25, 0.30],
        "read_sim_tau": [0.10, 0.20, 0.30],
        "importance_mode": ["delta", "energy"],
        "importance_norm": ["raw", "batch"],
        "mem_topk": [4, 8],
        "mem_temperature": [0.7, 1.0],
        "mem_p_ratio": [0.25],
        "imp_alpha": [1.0],
        "write_max_per_step": [1],
        "class_balanced_mem": [True],
        "subject_balanced_mem": [False, True],
        "site_balanced_mem": [False],
        "balance_strength": [0.02, 0.05],
        "transition_write": [False],
        "transition_ema_alpha": [0.3],
    }


# =========================================================
# Two-stage search
# =========================================================
def two_stage_search(
    dataset_name: str,
    session: str,
    base_dir: str,
    seq_len: int,
    stride: int,
    quick_epochs: int,
    full_epochs: int,
    max_subjects_stage1: int,
    seed_base: int,
    augment: bool,
    batch_size: int,
    lr: float,
    weight_decay: float,
    search_space: Dict[str, List[Any]],
    fixed_arch: Dict[str, Any],
    topk_stage2: int = 2,
    train_shuffle: bool = True,
    no_val: bool = False,
    fixed_epochs: int = 50,
    patience: int = 8,
    val_ratio: float = 0.15,
):
    if no_val:
        raise ValueError("--no_val is disabled for two-stage search because it would force test-set model selection.")

    keys = list(search_space.keys())
    combos = list(itertools.product(*[search_space[k] for k in keys]))

    print("\n================ Stage 1 (Quick) ================\n")
    s1 = []
    for vals in combos:
        cfg = dict(zip(keys, vals))
        test_summary, val_summary, test_metrics_all, val_metrics_all = run_loso_session(
            dataset_name=dataset_name,
            session=session,
            base_dir=base_dir,
            seq_len=seq_len,
            stride=stride,
            epochs=quick_epochs,
            augment=augment,
            seed_base=seed_base,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            fixed_arch=fixed_arch,
            model_cfg=cfg,
            patience=patience,
            val_ratio=val_ratio,
            no_val=no_val,
            fixed_epochs=fixed_epochs,
            max_subjects=max_subjects_stage1,
            transpose=fixed_arch["transpose"],
            verbose=False,
            train_shuffle=train_shuffle,
        )
        s1.append({
            "cfg": cfg,
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": test_metrics_all,
            "fold_val_metrics": val_metrics_all,
            "mean_val_macro_f1": val_summary["macro_f1"]["mean"],
            "mean_test_macro_f1": test_summary["macro_f1"]["mean"],
        })
        print(
            f"[S1] {cfg}  "
            f"val_macro_f1={val_summary['macro_f1']['mean']:.4f} "
            f"val_bal_acc={val_summary['bal_acc']['mean']:.4f} "
            f"val_auroc={val_summary['auroc']['mean']:.4f} "
            f"test_acc={test_summary['acc']['mean']:.4f} "
            f"test_bal_acc={test_summary['bal_acc']['mean']:.4f} "
            f"test_macro_f1={test_summary['macro_f1']['mean']:.4f} "
            f"test_auroc={test_summary['auroc']['mean']:.4f}"
        )

    s1_sorted = sorted(s1, key=lambda x: x["mean_val_macro_f1"], reverse=True)
    cand = s1_sorted[:topk_stage2]

    print("\nStage1 top candidates:")
    for c in cand:
        print(
            "  ", c["cfg"],
            "val_macro_f1=", round(c["mean_val_macro_f1"], 4),
            "test_bal_acc=", round(c["test_metrics"]["bal_acc"]["mean"], 4),
            "test_macro_f1=", round(c["mean_test_macro_f1"], 4),
            "test_auroc=", round(c["test_metrics"]["auroc"]["mean"], 4),
        )

    print("\n================ Stage 2 (Full) ================\n")
    s2 = []
    for c in cand:
        cfg = c["cfg"]
        test_summary, val_summary, test_metrics_all, val_metrics_all = run_loso_session(
            dataset_name=dataset_name,
            session=session,
            base_dir=base_dir,
            seq_len=seq_len,
            stride=stride,
            epochs=full_epochs,
            augment=augment,
            seed_base=seed_base,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            fixed_arch=fixed_arch,
            model_cfg=cfg,
            patience=patience,
            val_ratio=val_ratio,
            no_val=no_val,
            fixed_epochs=fixed_epochs,
            max_subjects=None,
            transpose=fixed_arch["transpose"],
            verbose=True,
            train_shuffle=train_shuffle,
        )
        s2.append({
            "cfg": cfg,
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": test_metrics_all,
            "fold_val_metrics": val_metrics_all,
            "mean_val_macro_f1": val_summary["macro_f1"]["mean"],
            "mean_test_macro_f1": test_summary["macro_f1"]["mean"],
        })
        print(
            f"[S2] {cfg}  "
            f"val_macro_f1={val_summary['macro_f1']['mean']:.4f} "
            f"val_bal_acc={val_summary['bal_acc']['mean']:.4f} "
            f"val_auroc={val_summary['auroc']['mean']:.4f} "
            f"test_acc={test_summary['acc']['mean']:.4f} "
            f"test_bal_acc={test_summary['bal_acc']['mean']:.4f} "
            f"test_macro_f1={test_summary['macro_f1']['mean']:.4f} "
            f"test_auroc={test_summary['auroc']['mean']:.4f}"
        )

    s2_sorted = sorted(s2, key=lambda x: x["mean_val_macro_f1"], reverse=True)
    best = s2_sorted[0]
    print("\n================ BEST ================\n")
    print(
        f"BEST cfg={best['cfg']}  "
        f"val_macro_f1={best['val_metrics']['macro_f1']['mean']:.4f} "
        f"val_bal_acc={best['val_metrics']['bal_acc']['mean']:.4f} "
        f"val_auroc={best['val_metrics']['auroc']['mean']:.4f} "
        f"test_acc={best['test_metrics']['acc']['mean']:.4f} "
        f"test_bal_acc={best['test_metrics']['bal_acc']['mean']:.4f} "
        f"test_macro_f1={best['test_metrics']['macro_f1']['mean']:.4f} "
        f"test_auroc={best['test_metrics']['auroc']['mean']:.4f}"
    )
    return best, s1_sorted, s2_sorted


# =========================================================
# Main
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="SEED-family online memory trainer.")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=list(DATASET_REGISTRY.keys()))
    parser.add_argument("--base_dir", type=str, required=True,
                        help="Root directory of selected dataset features.")
    parser.add_argument("--sessions", type=str, nargs="*", default=None,
                        help="Optional session list, e.g. --sessions 1 2 3")
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--quick_epochs", type=int, default=10)
    parser.add_argument("--full_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--max_subjects_stage1", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--topk_stage2", type=int, default=2)
    parser.add_argument("--no_val", action="store_true",
                        help="Disabled for two-stage search; kept only to fail loudly if an old command uses it.")
    parser.add_argument("--fixed_epochs", type=int, default=50,
                        help="Training epochs when --no_val is enabled.")
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true",
                        help="Enable shuffling in train loader.")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false",
                        help="Disable train-loader shuffling to keep strict online order.")
    parser.set_defaults(train_shuffle=True)
    parser.add_argument("--save_name", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed_base)

    dataset_name = args.dataset
    base_dir = args.base_dir
    sessions = args.sessions if args.sessions is not None else DATASET_REGISTRY[dataset_name]["sessions"]

    fixed_arch = dict(
        K=2,
        num_head=8,
        dim_head=16,
        hidden_graph=32,
        dropout=0.25,
        encoder_type="Cheby",
        transpose=True,
    )

    search_space = get_default_search_space()

    results = {
        "dataset": dataset_name,
        "protocol": {
            "split": "subject_level_LOSO",
            "no_validation": bool(args.no_val),
            "model_selection": "best_val_macro_f1",
            "hyperparameter_selection": "mean_validation_macro_f1",
            "reported_metrics": ["balanced_accuracy", "macro_f1", "macro_ovr_auroc"],
            "test_usage": "report_only_after_selection",
            "normalization": "train_subjects_only_per_fold",
            "fixed_epochs": args.fixed_epochs if args.no_val else None,
        },
        "sessions": {},
    }
    for sess in sessions:
        print(f"\n\n#################### {dataset_name} Session {sess} | EmT_OnlineTokenMemory ####################")
        best, s1, s2 = two_stage_search(
            dataset_name=dataset_name,
            session=sess,
            base_dir=base_dir,
            seq_len=args.seq_len,
            stride=args.stride,
            quick_epochs=args.quick_epochs,
            full_epochs=args.full_epochs,
            max_subjects_stage1=args.max_subjects_stage1,
            seed_base=args.seed_base,
            augment=args.augment,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            search_space=search_space,
            fixed_arch=fixed_arch,
            topk_stage2=args.topk_stage2,
            train_shuffle=args.train_shuffle,
            no_val=args.no_val,
            fixed_epochs=args.fixed_epochs,
            patience=args.patience,
            val_ratio=args.val_ratio,
        )
        results["sessions"][sess] = {"best": best, "stage1": s1, "stage2": s2}

    if args.save_name is None:
        save_name = f"{dataset_name}_online_memory_search_seq{args.seq_len}_stride{args.stride}.json"
    else:
        save_name = args.save_name

    with open(save_name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nSaved:", save_name)


if __name__ == "__main__":
    main()
