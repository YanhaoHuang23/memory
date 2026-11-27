import argparse
import copy
import csv
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

from EmT import EmT
from EmT_online_memory import EmT_OnlineTokenMemory


CUDA_TRAMPOLINE = (
    "import runpy, sys, torch; "
    "print('cuda_prewarm', torch.cuda.is_available(), torch.cuda.device_count()); "
    "script=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(script, run_name='__main__')"
)

# Temporal boundaries are expressed in raw recording samples.  Sequence windows
# are admitted only when their full extent lies inside the assigned interval.
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.80


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_device(cuda_device: int) -> torch.device:
    if torch.cuda.is_available():
        torch.cuda.set_device(cuda_device)
        return torch.device(f"cuda:{cuda_device}")
    return torch.device("cpu")


def parse_subject_id(name: str) -> str:
    return name.split("_", 1)[0]


@dataclass(frozen=True)
class ExperimentRecord:
    name: str
    subject_id: str
    feature_path: Path
    label_path: Path


def list_records(base_dir: str, feature_dir: str = "EEG_Feature_5Bands") -> List[ExperimentRecord]:
    base = Path(base_dir)
    records = []
    for feature_path in sorted((base / feature_dir).glob("*.mat")):
        label_path = base / "perclos_labels" / feature_path.name
        if not label_path.exists():
            continue
        records.append(
            ExperimentRecord(
                name=feature_path.name,
                subject_id=parse_subject_id(feature_path.name),
                feature_path=feature_path,
                label_path=label_path,
            )
        )
    return records


def load_record(record: ExperimentRecord, feature_key: str) -> Tuple[np.ndarray, np.ndarray]:
    data = sio.loadmat(record.feature_path)[feature_key].astype(np.float32)
    label = sio.loadmat(record.label_path)["perclos"].reshape(-1).astype(np.float32)
    # Official format is channel * sample * band. Model expects sample * channel * band.
    data = np.transpose(data, (1, 0, 2))
    n = min(data.shape[0], label.shape[0])
    data = data[:n]
    label = label[:n]
    return data, label


def temporal_spans(record: ExperimentRecord, feature_key: str) -> Dict[str, Tuple[int, int]]:
    """Return non-overlapping train, validation and test spans for one recording."""
    _, labels = load_record(record, feature_key)
    n_samples = len(labels)
    train_end = int(TRAIN_FRACTION * n_samples)
    validation_end = int(VALIDATION_FRACTION * n_samples)
    if not (0 < train_end < validation_end < n_samples):
        raise ValueError(f"Invalid temporal boundaries for {record.name}: n={n_samples}")
    return {
        "train": (0, train_end),
        "validation": (train_end, validation_end),
        "test": (validation_end, n_samples),
    }


def make_sequences(
    data: np.ndarray,
    label: np.ndarray,
    seq_len: int,
    stride: int,
    mode: str,
    threshold: float,
    index_start: int = 0,
    index_end: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if index_end is None:
        index_end = len(label)
    xs, ys, starts = [], [], []
    max_start = index_end - seq_len
    if max_start < index_start:
        return None, None, None
    for start in range(index_start, max_start + 1, stride):
        end = start + seq_len
        y_mean = float(np.nanmean(label[start:end]))
        xs.append(data[start:end])
        starts.append(start)
        if mode == "classification":
            ys.append(int(y_mean >= threshold))
        else:
            ys.append(y_mean)
    if not xs:
        return None, None, None
    y_dtype = np.int64 if mode == "classification" else np.float32
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=y_dtype), np.asarray(starts, dtype=np.int64)


def normalize_by_train(x_train: np.ndarray, *arrays: Optional[np.ndarray]):
    mean_ = x_train.reshape(-1, x_train.shape[-2], x_train.shape[-1]).mean(axis=0, keepdims=True)
    std_ = x_train.reshape(-1, x_train.shape[-2], x_train.shape[-1]).std(axis=0, keepdims=True)
    std_ = np.where(std_ < 1e-6, 1.0, std_)
    out = [(x_train - mean_) / std_]
    for arr in arrays:
        out.append(None if arr is None else (arr - mean_) / std_)
    return out


class SeedVIGDataset(Dataset):
    def __init__(self, x, y, subject_ids=None):
        self.x = x.astype(np.float32)
        self.y = y
        if subject_ids is None:
            subject_ids = np.full((len(y),), -1, dtype=np.int64)
        self.subject_ids = subject_ids.astype(np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.x[idx], dtype=torch.float32),
            torch.tensor(self.y[idx]),
            torch.tensor(self.subject_ids[idx], dtype=torch.long),
        )


def make_loader(x, y, subject_ids, batch_size, shuffle):
    return DataLoader(
        SeedVIGDataset(x, y, subject_ids),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


def concat_parts(parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]]):
    xs, ys, sids, metas = [], [], [], []
    for x, y, sid, meta in parts:
        xs.append(x)
        ys.append(y)
        sids.append(sid)
        metas.extend(meta)
    if not xs:
        return None, None, None, []
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(sids, axis=0), metas


def part_from_record(
    record: ExperimentRecord,
    subject_to_int: Dict[str, int],
    feature_key: str,
    seq_len: int,
    stride: int,
    mode: str,
    threshold: float,
    index_start: int = 0,
    index_end: Optional[int] = None,
):
    data, label = load_record(record, feature_key)
    x, y, starts = make_sequences(data, label, seq_len, stride, mode, threshold, index_start, index_end)
    if x is None:
        return None
    sid = np.full((len(y),), subject_to_int[record.subject_id], dtype=np.int64)
    meta = [
        {
            "experiment": record.name,
            "subject_id": record.subject_id,
            "start": int(st),
        }
        for st in starts
    ]
    return x, y, sid, meta


def assert_cross_subject_forward_temporal_integrity(
    split_data: Dict, sequence_length: int
) -> Dict:
    """Fail fast if a CSFT fold violates subject or temporal isolation."""
    split = split_data["split"]
    target_subject = split["target_subject"]
    source_subjects = set(split["source_subjects"])
    train_meta = split_data["train"][3]
    validation_meta = split_data["val"][3]
    test_meta = split_data["test"][3]

    train_subjects = {item["subject_id"] for item in train_meta}
    validation_subjects = {item["subject_id"] for item in validation_meta}
    test_subjects = {item["subject_id"] for item in test_meta}
    if target_subject in train_subjects or target_subject in validation_subjects:
        raise AssertionError(f"Target subject {target_subject} leaked into source data.")
    if test_subjects != {target_subject}:
        raise AssertionError(f"Test contains unexpected subject IDs: {sorted(test_subjects)}")
    if not train_subjects.issubset(source_subjects) or not validation_subjects.issubset(source_subjects):
        raise AssertionError("A non-source subject was found in train or validation metadata.")

    phase_meta = {
        "train": train_meta,
        "validation": validation_meta,
        "test": test_meta,
    }
    for phase, metadata in phase_meta.items():
        for item in metadata:
            lower, upper = split["record_spans"][item["experiment"]][phase]
            start = int(item["start"])
            if start < lower or start + sequence_length > upper:
                raise AssertionError(
                    f"Window {item['experiment']}:{start} crosses the {phase} boundary."
                )

    return {
        "passed": True,
        "target_subject": target_subject,
        "source_subjects": sorted(source_subjects, key=lambda x: int(x)),
        "train_subjects_observed": sorted(train_subjects, key=lambda x: int(x)),
        "validation_subjects_observed": sorted(validation_subjects, key=lambda x: int(x)),
        "test_subjects_observed": sorted(test_subjects, key=lambda x: int(x)),
        "n_train_sequences": len(train_meta),
        "n_validation_sequences": len(validation_meta),
        "n_test_sequences": len(test_meta),
        "target_calibration_used": False,
        "normalization_fit_partition": "source_train_only",
        "memory_write_partition": "source_train_only",
        "checkpoint_selection_partition": "source_validation_only",
    }


def build_split(
    records: Sequence[ExperimentRecord],
    subject_to_int: Dict[str, int],
    feature_key: str,
    seq_len: int,
    stride: int,
    mode: str,
    threshold: float,
    protocol: str,
    fold_index: int,
    seed_base: int,
):
    if protocol == "official5fold":
        rec_i = fold_index // 5
        fold = fold_index % 5
        record = records[rec_i]
        block = 885 // 5
        spans = [(i * block, (i + 1) * block if i < 4 else 885) for i in range(5)]
        test_span = spans[fold]
        val_fold = [i for i in range(5) if i != fold][0]
        val_span = spans[val_fold]
        train_parts = []
        for i, span in enumerate(spans):
            if i in {fold, val_fold}:
                continue
            part = part_from_record(record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *span)
            if part is not None:
                train_parts.append(part)
        val_part = part_from_record(record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *val_span)
        test_part = part_from_record(record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *test_span)
        split = {
            "protocol": protocol,
            "fold": fold_index,
            "experiment": record.name,
            "subject_id": record.subject_id,
            "test_block": fold,
            "val_block": val_fold,
        }
    elif protocol == "loso_subject":
        subjects = sorted({r.subject_id for r in records}, key=lambda x: int(x))
        test_subject = subjects[fold_index]
        train_subjects = [s for s in subjects if s != test_subject]
        rng = random.Random(seed_base + fold_index + 10000)
        shuffled = train_subjects[:]
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * 0.15)))
        val_subjects = set(shuffled[:n_val])
        train_parts, val_parts, test_parts = [], [], []
        for record in records:
            part = part_from_record(record, subject_to_int, feature_key, seq_len, stride, mode, threshold)
            if part is None:
                continue
            if record.subject_id == test_subject:
                test_parts.append(part)
            elif record.subject_id in val_subjects:
                val_parts.append(part)
            else:
                train_parts.append(part)
        val_part = concat_parts(val_parts)
        test_part = concat_parts(test_parts)
        split = {
            "protocol": protocol,
            "fold": fold_index,
            "test_subject": test_subject,
            "val_subjects": sorted(val_subjects, key=lambda x: int(x)),
        }
    elif protocol == "forward_temporal":
        record = records[fold_index]
        spans = temporal_spans(record, feature_key)
        train_span = spans["train"]
        val_span = spans["validation"]
        test_span = spans["test"]
        train_parts = [part_from_record(record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *train_span)]
        train_parts = [p for p in train_parts if p is not None]
        val_part = part_from_record(record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *val_span)
        test_part = part_from_record(record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *test_span)
        split = {
            "protocol": protocol,
            "fold": fold_index,
            "experiment": record.name,
            "subject_id": record.subject_id,
            "train_span": train_span,
            "val_span": val_span,
            "test_span": test_span,
        }
    elif protocol == "cross_subject_forward_temporal":
        subjects = sorted({r.subject_id for r in records}, key=lambda x: int(x))
        target_subject = subjects[fold_index]
        source_records = [r for r in records if r.subject_id != target_subject]
        target_records = [r for r in records if r.subject_id == target_subject]
        if not source_records or not target_records:
            raise ValueError(f"Invalid CSFT split for target subject {target_subject}")

        train_parts, val_parts, test_parts = [], [], []
        record_spans = {}
        for record in source_records:
            spans = temporal_spans(record, feature_key)
            record_spans[record.name] = spans
            train_part = part_from_record(
                record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *spans["train"]
            )
            validation_part = part_from_record(
                record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *spans["validation"]
            )
            if train_part is not None:
                train_parts.append(train_part)
            if validation_part is not None:
                val_parts.append(validation_part)
        for record in target_records:
            spans = temporal_spans(record, feature_key)
            record_spans[record.name] = spans
            test_part = part_from_record(
                record, subject_to_int, feature_key, seq_len, stride, mode, threshold, *spans["test"]
            )
            if test_part is not None:
                test_parts.append(test_part)

        train_parts = [p for p in train_parts if p is not None]
        val_part = concat_parts(val_parts)
        test_part = concat_parts(test_parts)
        split = {
            "protocol": protocol,
            "fold": fold_index,
            "target_subject": target_subject,
            "source_subjects": sorted({r.subject_id for r in source_records}, key=lambda x: int(x)),
            "source_records": [r.name for r in source_records],
            "target_records": [r.name for r in target_records],
            "record_spans": record_spans,
            "target_calibration_used": False,
            "target_subject_encoded": int(subject_to_int[target_subject]),
            "source_subjects_encoded": sorted(
                int(subject_to_int[s]) for s in {r.subject_id for r in source_records}
            ),
        }
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    if protocol in {"official5fold", "forward_temporal", "cross_subject_forward_temporal"}:
        x_tr, y_tr, sid_tr, train_meta = concat_parts(train_parts)
        if val_part is None or test_part is None:
            return None
        x_val, y_val, sid_val, val_meta = val_part
        x_te, y_te, sid_te, test_meta = test_part
    else:
        x_tr, y_tr, sid_tr, train_meta = concat_parts(train_parts)
        x_val, y_val, sid_val, val_meta = val_part
        x_te, y_te, sid_te, test_meta = test_part

    if x_tr is None or x_val is None or x_te is None:
        return None
    x_tr, x_val, x_te = normalize_by_train(x_tr, x_val, x_te)
    split_data = {
        "train": (x_tr.astype(np.float32), y_tr, sid_tr, train_meta),
        "val": (x_val.astype(np.float32), y_val, sid_val, val_meta),
        "test": (x_te.astype(np.float32), y_te, sid_te, test_meta),
        "split": split,
    }
    if protocol == "cross_subject_forward_temporal":
        split_data["integrity_audit"] = assert_cross_subject_forward_temporal_integrity(
            split_data, seq_len
        )
    return split_data


def num_folds(protocol: str, records: Sequence[ExperimentRecord]) -> int:
    if protocol == "official5fold":
        return len(records) * 5
    if protocol in {"loso_subject", "cross_subject_forward_temporal"}:
        return len({r.subject_id for r in records})
    if protocol == "forward_temporal":
        return len(records)
    raise ValueError(protocol)


def parse_topk(value):
    if value is None or str(value).lower() in {"none", "null", "-1"}:
        return None
    return int(value)


def build_model(args, mode: str, device: torch.device):
    num_class = 2 if mode == "classification" else 1
    common = dict(
        layers_graph=(1, 2),
        layers_transformer=4,
        num_adj=2,
        num_chan=args.num_chan,
        num_feature=args.num_feat,
        hidden_graph=32,
        K=2,
        num_head=8,
        dim_head=16,
        dropout=0.25,
        num_class=num_class,
        graph2token="Linear",
        encoder_type="Cheby",
        alpha=0.25,
    )
    if args.method == "emt":
        return EmT(**common).to(device)
    model_cfg = dict(
        mem_size=args.mem_size,
        mem_lam=args.mem_lam,
        mem_write_tau=args.mem_write_tau,
        read_sim_tau=args.read_sim_tau,
        importance_mode=args.importance_mode,
        importance_norm=args.importance_norm,
        mem_topk=parse_topk(args.mem_topk),
        mem_temperature=args.mem_temperature,
        mem_p_ratio=args.mem_p_ratio,
        imp_alpha=args.imp_alpha,
        write_max_per_step=args.write_max_per_step,
        bypass_init_bias=args.bypass_init_bias,
    )
    return EmT_OnlineTokenMemory(**common, **model_cfg).to(device)


@torch.no_grad()
def evaluate_regression(loader, model, args, device):
    model.eval()
    y_true, y_pred, meta_sim = [], [], []
    for x, y, sid in loader:
        x = x.to(device)
        y = y.float().to(device)
        if args.method == "memory":
            out = model(x, mem_update=False, subject_ids=sid.to(device), return_memory_info=args.collect_memory_info)
            if args.collect_memory_info:
                pred, stats = out
                sim = stats["max_sim"].float().mean(dim=1).cpu().numpy()
                meta_sim.extend(sim.tolist())
            else:
                pred = out
        else:
            pred = model(x)
        pred = pred.squeeze(-1).detach().cpu().numpy()
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(pred.tolist())
    return regression_metrics(y_true, y_pred), y_true, y_pred, meta_sim


@torch.no_grad()
def evaluate_classification(loader, model, args, device):
    model.eval()
    y_true, y_pred, y_prob, meta_sim = [], [], [], []
    for x, y, sid in loader:
        x = x.to(device)
        y = y.long().to(device)
        if args.method == "memory":
            out = model(
                x,
                mem_update=False,
                subject_ids=sid.to(device),
                return_memory_info=args.collect_memory_info,
            )
            if args.collect_memory_info:
                logits, stats = out
                sim = stats["max_sim"].float().mean(dim=1).cpu().numpy()
                meta_sim.extend(sim.tolist())
            else:
                logits = out
        else:
            logits = model(x)
        prob = torch.softmax(logits, dim=1)[:, 1]
        pred = logits.argmax(dim=1)
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())
        y_prob.extend(prob.detach().cpu().numpy().tolist())
    return classification_metrics(y_true, y_pred, y_prob), y_true, y_pred, y_prob, meta_sim


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1:
        pear = pearsonr(y_true, y_pred)
        spear = spearmanr(y_true, y_pred)
        pearson = float(pear.statistic)
        pearson_p = float(pear.pvalue)
        spearman = float(spear.statistic)
        spearman_p = float(spear.pvalue)
    else:
        pearson = pearson_p = spearman = spearman_p = float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "rmse": rmse,
        "mae": float(mae),
        "pearson": pearson,
        "pearson_p": pearson_p,
        "spearman": spearman,
        "spearman_p": spearman_p,
        "r2": r2,
    }


def expected_calibration_error(y_true, prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if not mask.any():
            continue
        conf = prob[mask].mean()
        acc = y_true[mask].mean()
        ece += mask.mean() * abs(acc - conf)
    return float(ece)


def classification_metrics(y_true, y_pred, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y_true, y_prob),
        "brier": float(np.mean((y_prob - y_true) ** 2)),
    }
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["auroc"] = float("nan")
    try:
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    except ValueError:
        out["auprc"] = float("nan")
    try:
        out["nll"] = float(log_loss(y_true, np.stack([1 - y_prob, y_prob], axis=1), labels=[0, 1]))
    except ValueError:
        out["nll"] = float("nan")
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    out["sensitivity"] = float(tp / (tp + fn)) if tp + fn else float("nan")
    out["specificity"] = float(tn / (tn + fp)) if tn + fp else float("nan")
    out["tp"] = tp
    out["tn"] = tn
    out["fp"] = fp
    out["fn"] = fn
    return out


def summarize_metrics(items: List[Dict], key: str):
    vals = []
    for item in items:
        value = item.get(key)
        if value is None:
            continue
        value = float(value)
        if math.isnan(value):
            continue
        vals.append(value)
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": mean(vals), "std": pstdev(vals) if len(vals) > 1 else 0.0, "n": len(vals)}


def audit_memory_provenance(model, split_data: Dict) -> Optional[Dict]:
    """Verify that a CSFT memory bank contains source-subject entries only."""
    if split_data["split"]["protocol"] != "cross_subject_forward_temporal":
        return None
    if not hasattr(model, "memory"):
        return None
    memory = model.memory
    n_items = memory.mem_len_total
    encoded_subjects = sorted({
        int(value)
        for value in memory.mem_subject[:n_items].detach().cpu().tolist()
        if int(value) >= 0
    })
    target = int(split_data["split"]["target_subject_encoded"])
    allowed = set(split_data["split"]["source_subjects_encoded"])
    if target in encoded_subjects:
        raise AssertionError("Target-subject metadata was written into the frozen memory bank.")
    if not set(encoded_subjects).issubset(allowed):
        raise AssertionError("Memory bank contains a non-source subject identifier.")
    return {
        "passed": True,
        "memory_summary": model.memory_summary(),
        "stored_subject_ids_encoded": encoded_subjects,
        "target_subject_encoded": target,
        "target_subject_written": False,
    }


def train_one_fold(split_data, args, device):
    mode = args.task
    x_tr, y_tr, sid_tr, train_meta = split_data["train"]
    x_val, y_val, sid_val, val_meta = split_data["val"]
    x_te, y_te, sid_te, test_meta = split_data["test"]
    tr_loader = make_loader(x_tr, y_tr, sid_tr, args.batch_size, args.train_shuffle)
    val_loader = make_loader(x_val, y_val, sid_val, args.batch_size, False)
    te_loader = make_loader(x_te, y_te, sid_te, args.batch_size, False)
    model = build_model(args, mode, device)
    if args.method == "memory":
        model.reset_memory()

    if mode == "classification":
        criterion = nn.CrossEntropyLoss().to(device)
    else:
        criterion = nn.MSELoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_score = -1e18
    best_state = None
    best_val_metrics = None
    bad = 0
    history = []

    for ep in range(args.epochs):
        model.train()
        total_loss = 0.0
        total = 0
        for x, y, sid in tr_loader:
            x = x.to(device)
            sid = sid.to(device)
            if mode == "classification":
                y_dev = y.long().to(device)
                if args.method == "memory":
                    logits = model(x, mem_update=True, write_labels=y_dev, subject_ids=sid)
                else:
                    logits = model(x)
                loss = criterion(logits, y_dev)
                bs = y_dev.numel()
            else:
                y_dev = y.float().to(device)
                if args.method == "memory":
                    pred = model(x, mem_update=True, subject_ids=sid).squeeze(-1)
                else:
                    pred = model(x).squeeze(-1)
                loss = criterion(pred, y_dev)
                bs = y_dev.numel()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * bs
            total += bs

        if mode == "classification":
            val_metrics, *_ = evaluate_classification(val_loader, model, args, device)
            score = val_metrics["auroc"] if not math.isnan(val_metrics["auroc"]) else val_metrics["bal_acc"]
        else:
            val_metrics, *_ = evaluate_regression(val_loader, model, args, device)
            score = -val_metrics["rmse"]
        scheduler.step(score)
        if score >= best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = val_metrics
            bad = 0
        else:
            bad += 1
        hist = {"epoch": ep, "train_loss": total_loss / total if total else 0.0, **{f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float))}}
        history.append(hist)
        if bad >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    memory_audit = audit_memory_provenance(model, split_data)
    if mode == "classification":
        test_metrics, y_true, y_pred, y_prob, sim = evaluate_classification(te_loader, model, args, device)
        predictions = {
            "meta": test_meta,
            "y_true": [int(v) for v in y_true],
            "y_pred": [int(v) for v in y_pred],
            "y_prob": [float(v) for v in y_prob],
            "memory_similarity": [float(v) for v in sim],
        }
    else:
        test_metrics, y_true, y_pred, sim = evaluate_regression(te_loader, model, args, device)
        predictions = {
            "meta": test_meta,
            "y_true": [float(v) for v in y_true],
            "y_pred": [float(v) for v in y_pred],
            "memory_similarity": [float(v) for v in sim],
        }
    return test_metrics, best_val_metrics, history, predictions, memory_audit


def run_experiment(args):
    device = set_device(args.cuda_device)
    set_seed(args.seed_base)
    records = list_records(args.base_dir, args.feature_dir)
    if args.max_experiments is not None:
        records = records[: args.max_experiments]
    subject_to_int = {sid: i for i, sid in enumerate(sorted({r.subject_id for r in records}, key=lambda x: int(x)))}
    args.num_chan = 17 if args.feature_dir == "EEG_Feature_5Bands" else 17
    args.num_feat = 5 if args.feature_dir.endswith("5Bands") else 25
    n_folds = num_folds(args.protocol, records)
    if args.max_folds is not None:
        n_folds = min(n_folds, args.max_folds)

    fold_test_metrics, fold_val_metrics, fold_splits, histories, predictions, integrity_audits, memory_audits = [], [], [], [], [], [], []
    for fold in range(n_folds):
        set_seed(args.seed_base + fold)
        split_data = build_split(
            records,
            subject_to_int,
            args.feature_key,
            args.seq_len,
            args.stride,
            args.task,
            args.threshold,
            args.protocol,
            fold,
            args.seed_base,
        )
        if split_data is None:
            continue
        print(f"\n[{args.task} {args.method} {args.protocol} fold={fold:03d}] split={split_data['split']}")
        test_metrics, val_metrics, history, pred, memory_audit = train_one_fold(split_data, args, device)
        fold_test_metrics.append(test_metrics)
        fold_val_metrics.append(val_metrics)
        fold_splits.append(split_data["split"])
        histories.append(history)
        predictions.append(pred)
        if "integrity_audit" in split_data:
            integrity_audits.append(split_data["integrity_audit"])
        if memory_audit is not None:
            memory_audits.append(memory_audit)
        metric_text = " ".join(
            f"{k}={v:.4f}" for k, v in test_metrics.items() if isinstance(v, float) and not math.isnan(v)
        )
        print(f"[fold={fold:03d}] {metric_text}")

    metric_keys = list(fold_test_metrics[0].keys()) if fold_test_metrics else []
    summary = {key: summarize_metrics(fold_test_metrics, key) for key in metric_keys}
    val_summary = {key: summarize_metrics(fold_val_metrics, key) for key in metric_keys}
    result = {
        "dataset": "SEED-VIG",
        "task": args.task,
        "method": args.method,
        "protocol": args.protocol,
        "base_dir": args.base_dir,
        "feature_dir": args.feature_dir,
        "feature_key": args.feature_key,
        "seq_len": args.seq_len,
        "stride": args.stride,
        "threshold": args.threshold if args.task == "classification" else None,
        "train_shuffle": args.train_shuffle,
        "model_cfg": memory_cfg(args) if args.method == "memory" else {},
        "test_metrics": summary,
        "val_metrics": val_summary,
        "fold_test_metrics": fold_test_metrics,
        "fold_val_metrics": fold_val_metrics,
        "fold_splits": fold_splits,
        "fold_histories": histories,
        "predictions": predictions,
        "integrity_audits": integrity_audits,
        "memory_audits": memory_audits,
    }
    save_path = Path(args.save_name)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if args.protocol == "cross_subject_forward_temporal":
        manifest_path = save_path.with_name(f"{save_path.stem}_split_manifest.json")
        manifest = {
            "dataset": "SEED-VIG",
            "protocol": args.protocol,
            "sequence_length": args.seq_len,
            "stride": args.stride,
            "train_fraction": TRAIN_FRACTION,
            "validation_fraction": VALIDATION_FRACTION - TRAIN_FRACTION,
            "test_fraction": 1.0 - VALIDATION_FRACTION,
            "train_shuffle": args.train_shuffle,
            "fold_splits": fold_splits,
            "integrity_audits": integrity_audits,
            "memory_audits": memory_audits,
        }
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print("Split manifest saved:", manifest_path)
    print("Saved:", save_path)
    print_summary(summary)


def memory_cfg(args):
    return {
        "mem_size": args.mem_size,
        "mem_lam": args.mem_lam,
        "mem_write_tau": args.mem_write_tau,
        "read_sim_tau": args.read_sim_tau,
        "importance_mode": args.importance_mode,
        "importance_norm": args.importance_norm,
        "mem_topk": parse_topk(args.mem_topk),
        "mem_temperature": args.mem_temperature,
        "mem_p_ratio": args.mem_p_ratio,
        "imp_alpha": args.imp_alpha,
        "write_max_per_step": args.write_max_per_step,
        "bypass_init_bias": args.bypass_init_bias,
    }


def print_summary(summary):
    chunks = []
    for key, item in summary.items():
        if item["mean"] is None:
            continue
        chunks.append(f"{key}={item['mean']:.4f}±{item['std']:.4f}")
    print("[SUMMARY]", " ".join(chunks))


def py_cmd(python_exe: str, script: str):
    return [python_exe, "-c", CUDA_TRAMPOLINE, script]


def run_job(name: str, cmd: List[str], log_path: Path, dry_run=False):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = " ".join(cmd)
    print("\n" + "=" * 100)
    print(name)
    print(text)
    print("log:", log_path)
    print("=" * 100)
    if dry_run:
        return
    with log_path.open("w", encoding="utf-8") as log:
        log.write(text + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"[{name}] {line}", end="")
            log.write(line)
        ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def append_common(cmd: List[str], args, task: str, method: str, protocol: str, save_name: Path, epochs: int, cuda_device: int):
    cmd.extend([
        "--mode", "single",
        "--task", task,
        "--method", method,
        "--protocol", protocol,
        "--base_dir", args.base_dir,
        "--feature_dir", args.feature_dir,
        "--feature_key", args.feature_key,
        "--seq_len", str(args.seq_len),
        "--stride", str(args.stride),
        "--epochs", str(epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--patience", str(args.patience),
        "--seed_base", str(args.seed_base),
        "--cuda_device", str(cuda_device),
        "--save_name", str(save_name),
    ])
    if args.smoke:
        cmd.extend(["--max_experiments", "3"])
        if protocol == "official5fold":
            cmd.extend(["--max_folds", "3"])
        else:
            cmd.extend(["--max_folds", "3"])
    if args.collect_memory_info or method == "memory":
        cmd.append("--collect_memory_info")
    if method == "memory":
        cmd.extend([
            "--no_train_shuffle",
            "--mem_size", str(args.mem_size),
            "--mem_lam", str(args.mem_lam),
            "--mem_write_tau", str(args.mem_write_tau),
            "--read_sim_tau", str(args.read_sim_tau),
            "--importance_mode", args.importance_mode,
            "--importance_norm", args.importance_norm,
            "--mem_topk", str(args.mem_topk),
            "--mem_temperature", str(args.mem_temperature),
            "--mem_p_ratio", str(args.mem_p_ratio),
            "--imp_alpha", str(args.imp_alpha),
            "--write_max_per_step", str(args.write_max_per_step),
            "--bypass_init_bias", str(args.bypass_init_bias),
        ])
    else:
        cmd.append("--train_shuffle")


def controller(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = 1 if args.smoke else args.epochs
    queues = {
        args.gpu_regression: [],
        args.gpu_classification: [],
    }

    reg_jobs = [
        ("regression", "emt", "official5fold"),
        ("regression", "memory", "official5fold"),
        ("regression", "emt", "loso_subject"),
        ("regression", "memory", "loso_subject"),
        ("regression", "emt", "forward_temporal"),
        ("regression", "memory", "forward_temporal"),
    ]
    cls_jobs = []
    for thr in args.thresholds:
        for protocol in ["loso_subject", "forward_temporal"]:
            cls_jobs.extend([
                ("classification", "emt", protocol, thr),
                ("classification", "memory", protocol, thr),
            ])

    for task, method, protocol in reg_jobs:
        name = f"seedvig_{task}_{protocol}_{method}"
        save = out_dir / "regression" / f"{name}.json"
        cmd = py_cmd(args.python_exe, "seedvig_experiment.py")
        append_common(cmd, args, task, method, protocol, save, epochs, args.gpu_regression)
        queues[args.gpu_regression].append((name, cmd, save.with_suffix(".log")))

    for task, method, protocol, thr in cls_jobs:
        name = f"seedvig_{task}_{protocol}_thr{str(thr).replace('.', 'p')}_{method}"
        save = out_dir / "classification" / f"{name}.json"
        cmd = py_cmd(args.python_exe, "seedvig_experiment.py")
        append_common(cmd, args, task, method, protocol, save, epochs, args.gpu_classification)
        cmd.extend(["--threshold", str(thr)])
        queues[args.gpu_classification].append((name, cmd, save.with_suffix(".log")))

    print("Output directory:", out_dir)
    print("Mode:", "smoke" if args.smoke else "full")
    print("Regression GPU:", args.gpu_regression, "jobs:", len(queues[args.gpu_regression]))
    print("Classification GPU:", args.gpu_classification, "jobs:", len(queues[args.gpu_classification]))
    for gpu, jobs in queues.items():
        print(f"\nGPU {gpu} queue")
        for i, (name, _, _) in enumerate(jobs, start=1):
            print(f"  {i}. {name}")

    def run_queue(gpu, jobs):
        print(f"\n[GPU {gpu}] starting {len(jobs)} jobs")
        for name, cmd, log_path in jobs:
            run_job(name, cmd, log_path, dry_run=args.dry_run)
        print(f"[GPU {gpu}] finished")

    with ThreadPoolExecutor(max_workers=len(queues)) as executor:
        futures = [executor.submit(run_queue, gpu, jobs) for gpu, jobs in queues.items()]
        for fut in futures:
            fut.result()
    summarize_run(out_dir)


def fmt_metric(item, scale=1.0):
    if item is None or item.get("mean") is None:
        return ""
    return f"{item['mean'] * scale:.4f}+/-{item['std'] * scale:.4f}"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def summarize_run(run_dir: Path):
    summary_dir = run_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    rows_reg = []
    for path in sorted((run_dir / "regression").glob("*.json")):
        data = load_json(path)
        # CSFT also writes split manifests into this directory.  Those files are
        # audit artefacts, not model-result archives, and intentionally omit
        # method-level metrics.
        if "method" not in data or "test_metrics" not in data:
            continue
        rows_reg.append({
            "Task": "PERCLOS regression",
            "Protocol": data["protocol"],
            "Method": "NeuroMem" if data["method"] == "memory" else "EmT",
            "RMSE": fmt_metric(data["test_metrics"].get("rmse")),
            "MAE": fmt_metric(data["test_metrics"].get("mae")),
            "Pearson r": fmt_metric(data["test_metrics"].get("pearson")),
            "Spearman rho": fmt_metric(data["test_metrics"].get("spearman")),
            "Path": str(path),
        })
    rows_cls = []
    for path in sorted((run_dir / "classification").glob("*.json")):
        data = load_json(path)
        if "method" not in data or "test_metrics" not in data:
            continue
        rows_cls.append({
            "Task": "Fatigue classification",
            "Protocol": data["protocol"],
            "Threshold": data["threshold"],
            "Method": "NeuroMem" if data["method"] == "memory" else "EmT",
            "ACC": fmt_metric(data["test_metrics"].get("acc"), 100.0),
            "Bal. Acc.": fmt_metric(data["test_metrics"].get("bal_acc"), 100.0),
            "Macro-F1": fmt_metric(data["test_metrics"].get("macro_f1"), 100.0),
            "AUROC": fmt_metric(data["test_metrics"].get("auroc"), 100.0),
            "AUPRC": fmt_metric(data["test_metrics"].get("auprc"), 100.0),
            "ECE": fmt_metric(data["test_metrics"].get("ece")),
            "Brier": fmt_metric(data["test_metrics"].get("brier")),
            "Path": str(path),
        })
    write_table(summary_dir / "seedvig_regression_table", rows_reg)
    write_table(summary_dir / "seedvig_classification_table", rows_cls)
    print("Summary saved:", summary_dir)


def write_table(prefix: Path, rows: List[Dict]):
    if not rows:
        return
    fields = list(rows[0].keys())
    with (prefix.with_suffix(".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_python = sys.executable
    parser = argparse.ArgumentParser(description="SEED-VIG EmT/NeuroMem regression and fatigue classification.")
    parser.add_argument("--mode", choices=["controller", "single", "summarize"], default="controller")
    parser.add_argument("--out_dir", default=f"runs/seedvig_neuromem_{stamp}")
    parser.add_argument("--python_exe", default=default_python)
    parser.add_argument("--base_dir", default="data/SEED-VIG")
    parser.add_argument("--feature_dir", default="EEG_Feature_5Bands")
    parser.add_argument("--feature_key", default="de_LDS")
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--method", choices=["emt", "memory"], default="emt")
    parser.add_argument(
        "--protocol",
        choices=[
            "official5fold",
            "loso_subject",
            "forward_temporal",
            "cross_subject_forward_temporal",
        ],
        default="loso_subject",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", type=float, nargs="*", default=[0.35, 0.4, 0.5])
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--gpu_regression", type=int, default=1)
    parser.add_argument("--gpu_classification", type=int, default=3)
    parser.add_argument("--save_name", default=None)
    parser.add_argument("--max_experiments", type=int, default=None)
    parser.add_argument("--max_folds", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--collect_memory_info", action="store_true")
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false")
    parser.set_defaults(train_shuffle=True)

    parser.add_argument("--mem_size", type=int, default=32)
    parser.add_argument("--mem_lam", type=float, default=0.4)
    parser.add_argument("--mem_write_tau", type=float, default=0.2)
    parser.add_argument("--read_sim_tau", type=float, default=0.2)
    parser.add_argument("--importance_mode", default="delta", choices=["delta", "energy"])
    parser.add_argument("--importance_norm", default="batch", choices=["batch", "raw", "log"])
    parser.add_argument("--mem_topk", default="8")
    parser.add_argument("--mem_temperature", type=float, default=1.0)
    parser.add_argument("--mem_p_ratio", type=float, default=0.25)
    parser.add_argument("--imp_alpha", type=float, default=1.0)
    parser.add_argument("--write_max_per_step", type=int, default=1)
    parser.add_argument("--bypass_init_bias", type=float, default=-2.0)
    args = parser.parse_args()
    if args.save_name is None:
        args.save_name = str(Path(args.out_dir) / f"seedvig_{args.task}_{args.protocol}_{args.method}.json")
    return args


def main():
    args = parse_args()
    if args.mode == "single":
        run_experiment(args)
    elif args.mode == "summarize":
        summarize_run(Path(args.out_dir))
    else:
        controller(args)


if __name__ == "__main__":
    main()
