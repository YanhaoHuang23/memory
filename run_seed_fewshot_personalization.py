import argparse
import copy
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, Dataset

import seed_online_memory_legacy_protocol as memory_legacy
import seed_original_emt_legacy_protocol as original_legacy
from seed_family_trainer import (
    DATASET_REGISTRY,
    load_seed_family_feature_file,
    make_sequences,
)


@dataclass(frozen=True)
class SubjectRecord:
    session: str
    name: str
    path: str
    subject_id: int


class OriginalFewShotDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.features[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class MemoryFewShotDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, subject_ids: np.ndarray):
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.subject_ids = subject_ids.astype(np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.features[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.subject_ids[idx], dtype=torch.long),
        )


def set_all_seeds(seed: int) -> None:
    original_legacy.set_seed(seed)
    memory_legacy.set_seed(seed)


def set_all_devices(cuda_device: int) -> None:
    original_legacy.set_runtime_device(cuda_device)
    memory_legacy.set_runtime_device(cuda_device)


def make_original_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        OriginalFewShotDataset(x, y),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


def make_memory_loader(
    x: np.ndarray,
    y: np.ndarray,
    sid: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        MemoryFewShotDataset(x, y, sid),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


def list_records(base_dir: str, session: str, max_subjects: Optional[int]) -> List[SubjectRecord]:
    dir_path = os.path.join(base_dir, str(session))
    names = sorted(os.listdir(dir_path))
    if max_subjects is not None:
        names = names[:max_subjects]
    records = []
    for idx, name in enumerate(names):
        records.append(
            SubjectRecord(
                session=str(session),
                name=name,
                path=os.path.join(dir_path, name),
                subject_id=idx,
            )
        )
    return records


def split_train_val(records: Sequence[SubjectRecord], val_ratio: float, seed: int) -> Tuple[List[SubjectRecord], List[SubjectRecord]]:
    candidates = list(records)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    n_val = max(1, int(round(len(candidates) * val_ratio)))
    n_val = min(n_val, len(candidates) - 1)
    val_records = sorted(candidates[:n_val], key=lambda r: r.name)
    train_records = sorted(candidates[n_val:], key=lambda r: r.name)
    return train_records, val_records


def load_raw_record(record: SubjectRecord, dataset: str) -> Tuple[np.ndarray, np.ndarray]:
    x, y = load_seed_family_feature_file(record.path, dataset_name=dataset, transpose=True)
    return x.astype(np.float32), y.astype(np.int64)


def compute_train_stats(records: Sequence[SubjectRecord], dataset: str) -> Tuple[np.ndarray, np.ndarray]:
    xs = []
    for record in records:
        x, _ = load_raw_record(record, dataset)
        xs.append(x)
    flat = np.concatenate(xs, axis=0)
    mean = flat.mean(axis=0, keepdims=True).astype(np.float32)
    std = flat.std(axis=0, keepdims=True).astype(np.float32) + 1e-8
    return mean, std


def load_sequence_records(
    records: Sequence[SubjectRecord],
    dataset: str,
    seq_len: int,
    stride: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], List[str]]:
    xs, ys, sids, names = [], [], [], []
    for record in records:
        raw_x, raw_y = load_raw_record(record, dataset)
        norm_x = ((raw_x - mean) / std).astype(np.float32)
        x_seq, y_seq = make_sequences(norm_x, raw_y, seq_len=seq_len, stride=stride)
        if x_seq is None:
            continue
        xs.append(x_seq.astype(np.float32))
        ys.append(y_seq.astype(np.int64))
        sids.append(np.full((len(y_seq),), record.subject_id, dtype=np.int64))
        names.extend([record.name] * len(y_seq))
    if not xs:
        return None, None, None, []
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(sids, axis=0), names


def parse_topk(value: str):
    if value is None or str(value).lower() in {"none", "null", "-1"}:
        return None
    return int(value)


def default_memory_config(dataset: str) -> Dict:
    cfg = {
        "mem_size": 32,
        "mem_lam": 0.4,
        "mem_write_tau": 0.20,
        "read_sim_tau": 0.20,
        "importance_mode": "delta",
        "mem_topk": None,
        "mem_temperature": 1.0,
        "mem_p_ratio": 0.25,
        "imp_alpha": 1.0,
        "write_max_per_step": 1,
    }
    if dataset == "SEED_IV":
        cfg["importance_mode"] = "energy"
        cfg["mem_topk"] = 8
    if dataset == "SEED_V":
        cfg["mem_temperature"] = 0.7
    return cfg


def fixed_arch() -> Dict:
    return dict(
        K=2,
        num_head=8,
        dim_head=16,
        hidden_graph=32,
        dropout=0.25,
        encoder_type="Cheby",
        transpose=True,
    )


@torch.no_grad()
def evaluate_original(model, x: np.ndarray, y: np.ndarray, num_class: int, batch_size: int) -> Dict:
    loader = make_original_loader(x, y, batch_size=batch_size, shuffle=False)
    return original_legacy.evaluate(loader, model, num_class=num_class)


@torch.no_grad()
def evaluate_memory_loader(model, loader: DataLoader, num_class: int, memory_impl: str) -> Dict:
    if memory_impl == "old":
        return memory_legacy.evaluate(loader, model, num_class=num_class)
    model.eval()
    ys, preds, probs = [], [], []
    for x, y, sid in loader:
        x, y, sid = x.to(memory_legacy.device), y.to(memory_legacy.device), sid.to(memory_legacy.device)
        logits = model(x, mem_update=False, subject_ids=sid)
        ys.append(y.cpu().numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not ys:
        return {"acc": 0.0, "bal_acc": 0.0, "macro_f1": 0.0, "auroc": float("nan")}
    return memory_legacy.compute_multiclass_metrics(
        np.concatenate(ys), np.concatenate(preds), np.concatenate(probs), num_class=num_class
    )


@torch.no_grad()
def evaluate_memory(model, x: np.ndarray, y: np.ndarray, sid: np.ndarray, num_class: int, batch_size: int,
                    memory_impl: str) -> Dict:
    loader = make_memory_loader(x, y, sid, batch_size=batch_size, shuffle=False)
    return evaluate_memory_loader(model, loader, num_class=num_class, memory_impl=memory_impl)


def train_original_base(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_class: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
) -> Tuple[Dict, Dict, List[Dict]]:
    criterion = nn.CrossEntropyLoss().to(original_legacy.device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    best_val_acc = -1.0
    best_state = None
    best_val_metrics = None
    bad = 0
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss, total, correct = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(original_legacy.device)
            y = y.to(original_legacy.device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = y.numel()
            total += bs
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y).sum().item())

        val_metrics = original_legacy.evaluate(val_loader, model, num_class=num_class)
        scheduler.step(val_metrics["acc"])
        if val_metrics["acc"] >= best_val_acc:
            best_val_acc = float(val_metrics["acc"])
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss / total) if total else 0.0,
                "train_acc": float(correct / total) if total else 0.0,
                "val_acc": float(val_metrics["acc"]),
                "val_bal_acc": float(val_metrics["bal_acc"]),
                "val_macro_f1": float(val_metrics["macro_f1"]),
                "val_auroc": float(val_metrics["auroc"]),
            }
        )
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return copy.deepcopy(model.state_dict()), best_val_metrics, history


def train_memory_base(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_class: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    memory_impl: str,
) -> Tuple[Dict, Dict, List[Dict]]:
    criterion = nn.CrossEntropyLoss().to(memory_legacy.device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    model.reset_memory()
    best_val_acc = -1.0
    best_state = None
    best_val_metrics = None
    bad = 0
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss, total, correct = 0.0, 0, 0
        for x, y, sid in train_loader:
            x, y, sid = x.to(memory_legacy.device), y.to(memory_legacy.device), sid.to(memory_legacy.device)
            if memory_impl == "current":
                logits = model(x, mem_update=True, write_labels=y, subject_ids=sid)
            else:
                logits = model(x, mem_update=True)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = y.numel()
            total += bs
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y).sum().item())

        val_metrics = evaluate_memory_loader(model, val_loader, num_class=num_class, memory_impl=memory_impl)
        scheduler.step(val_metrics["acc"])
        if val_metrics["acc"] >= best_val_acc:
            best_val_acc = float(val_metrics["acc"])
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss / total) if total else 0.0,
                "train_acc": float(correct / total) if total else 0.0,
                "val_acc": float(val_metrics["acc"]),
                "val_bal_acc": float(val_metrics["bal_acc"]),
                "val_macro_f1": float(val_metrics["macro_f1"]),
                "val_auroc": float(val_metrics["auroc"]),
            }
        )
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return copy.deepcopy(model.state_dict()), best_val_metrics, history


def set_trainable_scope(model, scope: str, freeze_memory: bool) -> List[str]:
    for param in model.parameters():
        param.requires_grad = False

    trainable = []
    for name, param in model.named_parameters():
        allow = False
        if scope == "full":
            allow = True
        elif scope == "classifier":
            allow = name.startswith("cls")
        elif scope == "classifier_last_transformer":
            allow = name.startswith("cls") or name.startswith("transformer.layers.3")
        else:
            raise ValueError(f"Unknown finetune scope: {scope}")
        if freeze_memory and name.startswith("memory"):
            allow = False
        if allow:
            param.requires_grad = True
            trainable.append(name)
    return trainable


def finetune_original(
    model,
    loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    scope: str,
) -> List[Dict]:
    trainable = set_trainable_scope(model, scope=scope, freeze_memory=False)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss().to(original_legacy.device)
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss, total, correct = 0.0, 0, 0
        for x, y in loader:
            x = x.to(original_legacy.device)
            y = y.to(original_legacy.device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = y.numel()
            total += bs
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y).sum().item())
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss / total) if total else 0.0,
                "train_acc": float(correct / total) if total else 0.0,
                "trainable_params": trainable if epoch == 0 else None,
            }
        )
    return history


def finetune_memory_frozen(
    model,
    loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    scope: str,
    memory_impl: str,
) -> List[Dict]:
    trainable = set_trainable_scope(model, scope=scope, freeze_memory=True)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss().to(memory_legacy.device)
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss, total, correct = 0.0, 0, 0
        for x, y, sid in loader:
            x, y, sid = x.to(memory_legacy.device), y.to(memory_legacy.device), sid.to(memory_legacy.device)
            if memory_impl == "current":
                logits = model(x, mem_update=False, subject_ids=sid)
            else:
                logits = model(x, mem_update=False)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = y.numel()
            total += bs
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y).sum().item())
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss / total) if total else 0.0,
                "train_acc": float(correct / total) if total else 0.0,
                "trainable_params": trainable if epoch == 0 else None,
            }
        )
    return history


def sample_kshot_per_class(
    y: np.ndarray,
    num_class: int,
    k: int,
    repeat_seed: int,
    guard_radius: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if k == 0:
        return np.array([], dtype=np.int64), np.arange(len(y), dtype=np.int64)

    rng = np.random.default_rng(repeat_seed)
    cal_indices = []
    for cls in range(num_class):
        candidates = np.flatnonzero(y == cls)
        if len(candidates) < k:
            return None
        picked = rng.choice(candidates, size=k, replace=False)
        cal_indices.extend(int(i) for i in picked)
    cal_indices = np.array(sorted(cal_indices), dtype=np.int64)

    keep = np.ones(len(y), dtype=bool)
    for idx in cal_indices:
        left = max(0, int(idx) - guard_radius)
        right = min(len(y), int(idx) + guard_radius + 1)
        keep[left:right] = False
    test_indices = np.flatnonzero(keep).astype(np.int64)
    if len(test_indices) == 0:
        return None
    return cal_indices, test_indices


def metric_payload(metrics: Dict) -> Dict:
    return {
        "acc": float(metrics.get("acc", 0.0)),
        "bal_acc": float(metrics.get("bal_acc", 0.0)),
        "macro_f1": float(metrics.get("macro_f1", 0.0)),
        "auroc": float(metrics.get("auroc", float("nan"))),
    }


def summarize_records(records: Sequence[Dict]) -> Dict:
    grouped = defaultdict(list)
    for item in records:
        key = (
            item["dataset"],
            item["session"],
            item["K"],
            item["method"],
        )
        grouped[key].append(item["metrics"])

    summary = []
    for (dataset, session, k, method), values in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3])):
        row = {
            "dataset": dataset,
            "session": session,
            "K": k,
            "method": method,
            "n": len(values),
        }
        for metric in ["acc", "bal_acc", "macro_f1", "auroc"]:
            arr = np.array([v[metric] for v in values], dtype=np.float64)
            arr = arr[~np.isnan(arr)]
            row[metric] = {
                "mean": float(arr.mean()) if len(arr) else float("nan"),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            }
        summary.append(row)
    return {"by_dataset_session_k_method": summary}


def compute_decision(summary: Dict, primary_metric: str, min_delta: float) -> Dict:
    rows = summary["by_dataset_session_k_method"]
    by_key = {(r["dataset"], r["session"], r["K"], r["method"]): r for r in rows}
    deltas = []
    for r in rows:
        if r["method"] != "NeuroMem_frozen_memory" or int(r["K"]) == 0:
            continue
        key = (r["dataset"], r["session"], r["K"], "EmT_finetune")
        base = by_key.get(key)
        if base is None:
            continue
        delta = r[primary_metric]["mean"] - base[primary_metric]["mean"]
        deltas.append(
            {
                "dataset": r["dataset"],
                "session": r["session"],
                "K": r["K"],
                "delta": float(delta),
            }
        )
    mean_delta = float(np.mean([d["delta"] for d in deltas])) if deltas else float("nan")
    max_delta = float(np.max([d["delta"] for d in deltas])) if deltas else float("nan")
    improved = bool((not math.isnan(mean_delta) and mean_delta > min_delta) or (not math.isnan(max_delta) and max_delta > min_delta))
    return {
        "primary_metric": primary_metric,
        "min_delta": min_delta,
        "mean_delta_neuromem_minus_emt": mean_delta,
        "max_delta_neuromem_minus_emt": max_delta,
        "per_k_deltas": deltas,
        "improved": improved,
        "fallback_recommended": not improved,
    }


def run_dataset(args, dataset: str, base_dir: str, sessions: Sequence[str]) -> Dict:
    num_class = DATASET_REGISTRY[dataset]["num_class"]
    arch = fixed_arch()
    mem_cfg = default_memory_config(dataset)
    if args.mem_topk_override is not None:
        mem_cfg["mem_topk"] = parse_topk(args.mem_topk_override)
    if args.mem_temperature_override is not None:
        mem_cfg["mem_temperature"] = args.mem_temperature_override
    if args.importance_mode_override is not None:
        mem_cfg["importance_mode"] = args.importance_mode_override

    records_out = []
    fold_meta = []

    for session in sessions:
        subject_records = list_records(base_dir, session, args.max_subjects)
        print(f"\n===== {dataset} session={session} subjects={len(subject_records)} =====", flush=True)
        for fold_i, test_record in enumerate(subject_records):
            if args.max_folds is not None and fold_i >= args.max_folds:
                break
            fold_seed = args.seed_base + fold_i + int(session) * 1000
            set_all_seeds(fold_seed)
            train_candidates = [r for r in subject_records if r.name != test_record.name]
            train_records, val_records = split_train_val(train_candidates, val_ratio=args.val_ratio, seed=fold_seed + 10000)
            mean, std = compute_train_stats(train_records, dataset)

            x_train, y_train, sid_train, train_names = load_sequence_records(train_records, dataset, args.seq_len, args.stride, mean, std)
            x_val, y_val, sid_val, val_names = load_sequence_records(val_records, dataset, args.seq_len, args.stride, mean, std)
            x_target, y_target, sid_target, _target_names = load_sequence_records([test_record], dataset, args.seq_len, args.stride, mean, std)
            if x_train is None or x_val is None or x_target is None:
                continue

            print(
                f"[{dataset} S{session} fold={fold_i:02d}] target={test_record.name} "
                f"train_seq={len(y_train)} val_seq={len(y_val)} target_seq={len(y_target)}",
                flush=True,
            )

            tr_orig = make_original_loader(x_train, y_train, batch_size=args.batch_size, shuffle=args.train_shuffle)
            val_orig = make_original_loader(x_val, y_val, batch_size=args.batch_size, shuffle=False)
            tr_mem = make_memory_loader(x_train, y_train, sid_train, batch_size=args.batch_size, shuffle=args.train_shuffle)
            val_mem = make_memory_loader(x_val, y_val, sid_val, batch_size=args.batch_size, shuffle=False)

            original_model = original_legacy.build_model(
                num_chan=x_train.shape[2],
                num_feat=x_train.shape[3],
                num_class=num_class,
                fixed_arch=arch,
            )
            orig_state, orig_val_metrics, orig_hist = train_original_base(
                original_model,
                tr_orig,
                val_orig,
                num_class=num_class,
                epochs=args.pretrain_epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
            )

            memory_model = memory_legacy.build_model(
                num_chan=x_train.shape[2],
                num_feat=x_train.shape[3],
                num_class=num_class,
                fixed_arch=arch,
                model_cfg=mem_cfg,
                memory_impl=args.memory_impl,
            )
            mem_state, mem_val_metrics, mem_hist = train_memory_base(
                memory_model,
                tr_mem,
                val_mem,
                num_class=num_class,
                epochs=args.pretrain_epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                memory_impl=args.memory_impl,
            )

            fold_meta.append(
                {
                    "dataset": dataset,
                    "session": session,
                    "fold": fold_i,
                    "test_subject": test_record.name,
                    "train_subjects": sorted(set(train_names)),
                    "val_subjects": sorted(set(val_names)),
                    "original_best_val": metric_payload(orig_val_metrics),
                    "memory_best_val": metric_payload(mem_val_metrics),
                    "original_pretrain_epochs": len(orig_hist),
                    "memory_pretrain_epochs": len(mem_hist),
                }
            )

            for k in args.k_values:
                repeat_iter = [0] if k == 0 else range(args.repeats)
                for repeat in repeat_iter:
                    split_seed = args.seed_base + fold_i * 10000 + int(session) * 1000 + k * 100 + repeat
                    split = sample_kshot_per_class(
                        y_target,
                        num_class=num_class,
                        k=k,
                        repeat_seed=split_seed,
                        guard_radius=args.guard_radius,
                    )
                    if split is None:
                        print(f"[Skip] {dataset} S{session} fold={fold_i:02d} K={k} repeat={repeat}: insufficient split", flush=True)
                        continue
                    cal_idx, test_idx = split
                    x_test = x_target[test_idx]
                    y_test = y_target[test_idx]
                    sid_test = sid_target[test_idx]

                    emt_model = original_legacy.build_model(
                        num_chan=x_train.shape[2],
                        num_feat=x_train.shape[3],
                        num_class=num_class,
                        fixed_arch=arch,
                    )
                    emt_model.load_state_dict(orig_state)
                    if k > 0:
                        cal_loader = make_original_loader(
                            x_target[cal_idx],
                            y_target[cal_idx],
                            batch_size=min(args.finetune_batch_size, max(1, len(cal_idx))),
                            shuffle=True,
                        )
                        finetune_original(
                            emt_model,
                            cal_loader,
                            epochs=args.finetune_epochs,
                            lr=args.finetune_lr,
                            weight_decay=args.weight_decay,
                            scope=args.finetune_scope,
                        )
                    emt_metrics = evaluate_original(emt_model, x_test, y_test, num_class=num_class, batch_size=args.batch_size)
                    records_out.append(
                        {
                            "dataset": dataset,
                            "session": session,
                            "fold": fold_i,
                            "test_subject": test_record.name,
                            "K": k,
                            "repeat": repeat,
                            "method": "EmT_finetune",
                            "n_calibration": int(len(cal_idx)),
                            "n_test": int(len(test_idx)),
                            "metrics": metric_payload(emt_metrics),
                        }
                    )

                    nm_model = memory_legacy.build_model(
                        num_chan=x_train.shape[2],
                        num_feat=x_train.shape[3],
                        num_class=num_class,
                        fixed_arch=arch,
                        model_cfg=mem_cfg,
                        memory_impl=args.memory_impl,
                    )
                    nm_model.load_state_dict(mem_state)
                    if k > 0:
                        cal_sid = sid_target[cal_idx]
                        cal_loader = make_memory_loader(
                            x_target[cal_idx],
                            y_target[cal_idx],
                            cal_sid,
                            batch_size=min(args.finetune_batch_size, max(1, len(cal_idx))),
                            shuffle=True,
                        )
                        finetune_memory_frozen(
                            nm_model,
                            cal_loader,
                            epochs=args.finetune_epochs,
                            lr=args.finetune_lr,
                            weight_decay=args.weight_decay,
                            scope=args.finetune_scope,
                            memory_impl=args.memory_impl,
                        )
                    nm_metrics = evaluate_memory(nm_model, x_test, y_test, sid_test, num_class=num_class,
                                                 batch_size=args.batch_size, memory_impl=args.memory_impl)
                    records_out.append(
                        {
                            "dataset": dataset,
                            "session": session,
                            "fold": fold_i,
                            "test_subject": test_record.name,
                            "K": k,
                            "repeat": repeat,
                            "method": "NeuroMem_frozen_memory",
                            "n_calibration": int(len(cal_idx)),
                            "n_test": int(len(test_idx)),
                            "metrics": metric_payload(nm_metrics),
                        }
                    )

                print(f"[Done] {dataset} S{session} fold={fold_i:02d} K={k}", flush=True)

    summary = summarize_records(records_out)
    decision = compute_decision(summary, primary_metric=args.primary_metric, min_delta=args.min_delta)
    return {
        "dataset": dataset,
        "base_dir": base_dir,
        "sessions": list(sessions),
        "memory_cfg": mem_cfg,
        "records": records_out,
        "fold_meta": fold_meta,
        "summary": summary,
        "decision": decision,
    }


def dataset_base_dir(dataset: str) -> str:
    mapping = {
        "SEED": "data/SEED/DE",
        "SEED_IV": "data/SEED_IV/DE",
        "SEED_V": "data/SEED-V/DE",
        "SEED_VII": "data/SEED-VII/DE",
    }
    return mapping[dataset]


def parse_args():
    parser = argparse.ArgumentParser(description="Few-shot personalization for SEED-family EmT vs NeuroMem.")
    parser.add_argument("--datasets", nargs="+", default=["SEED"], choices=list(DATASET_REGISTRY.keys()))
    parser.add_argument("--base_dir", default=None, help="Override base_dir when running a single dataset.")
    parser.add_argument("--sessions", nargs="*", default=None)
    parser.add_argument("--out_dir", default="runs/seed_fewshot_personalization")
    parser.add_argument("--save_name", default=None)
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--memory_impl", choices=["current", "old"], default="current")
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false")
    parser.set_defaults(train_shuffle=False)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--k_values", type=int, nargs="+", default=[0, 1, 3, 5, 10])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--guard_radius", type=int, default=None)
    parser.add_argument("--max_subjects", type=int, default=None)
    parser.add_argument("--max_folds", type=int, default=None)
    parser.add_argument("--pretrain_epochs", type=int, default=50)
    parser.add_argument("--finetune_epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--finetune_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--finetune_scope", default="classifier_last_transformer", choices=["classifier", "classifier_last_transformer", "full"])
    parser.add_argument("--primary_metric", default="bal_acc", choices=["acc", "bal_acc", "macro_f1", "auroc"])
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--stop_on_improvement", action="store_true")
    parser.add_argument("--mem_topk_override", default=None)
    parser.add_argument("--mem_temperature_override", type=float, default=None)
    parser.add_argument("--importance_mode_override", choices=["delta", "energy"], default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.guard_radius is None:
        args.guard_radius = int(math.ceil(args.seq_len / args.stride))
    if args.smoke:
        args.k_values = [0, 1]
        args.repeats = 2
        args.max_subjects = args.max_subjects or 4
        args.max_folds = args.max_folds or 2
        args.pretrain_epochs = min(args.pretrain_epochs, 2)
        args.finetune_epochs = min(args.finetune_epochs, 2)

    set_all_devices(args.cuda_device)
    set_all_seeds(args.seed_base)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "protocol": {
            "base_split": "subject_level_LOSO",
            "personalization": "K_shot_per_class",
            "k_values": args.k_values,
            "repeats": args.repeats,
            "guard_radius": args.guard_radius,
            "normalization": "train_subjects_only_per_fold_channel_band_zscore",
            "memory_update_during_personalization": False,
            "memory_impl": args.memory_impl,
            "train_shuffle": args.train_shuffle,
            "finetune_scope": args.finetune_scope,
            "fallback_rule": "continue_to_next_dataset_when_NeuroMem_minus_EmT_delta_is_not_positive",
        },
        "args": vars(args),
        "datasets": [],
    }

    for dataset in args.datasets:
        if args.base_dir is not None and len(args.datasets) == 1:
            base_dir = args.base_dir
        else:
            base_dir = dataset_base_dir(dataset)
        sessions = args.sessions if args.sessions is not None else DATASET_REGISTRY[dataset]["sessions"]
        result = run_dataset(args, dataset=dataset, base_dir=base_dir, sessions=sessions)
        payload["datasets"].append(result)
        print(
            f"\n[Decision] {dataset}: improved={result['decision']['improved']} "
            f"mean_delta={result['decision']['mean_delta_neuromem_minus_emt']:.4f} "
            f"max_delta={result['decision']['max_delta_neuromem_minus_emt']:.4f}",
            flush=True,
        )
        if args.stop_on_improvement and result["decision"]["improved"]:
            break

    save_path = Path(args.save_name) if args.save_name else out_dir / "fewshot_personalization.json"
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {save_path}", flush=True)


if __name__ == "__main__":
    main()
