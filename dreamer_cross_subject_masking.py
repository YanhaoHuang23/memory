#!/usr/bin/env python3
"""Prespecified cross-subject DREAMER valence masking sensitivity analysis.

For every requested LOSO participant, this script reproduces the reported
train-online/test-frozen NeuroMem protocol, then masks one normalized channel
or frequency band at a time across all held-out windows. It writes every fold,
including null and adverse effects; no participant is selected after seeing
the masking result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import dreamer_online_loso as dlo
from dreamer_retrieval_case_study import architecture


ROOT = Path(__file__).resolve().parent
CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
BANDS = ["Theta", "Alpha", "Beta", "Gamma"]


@torch.no_grad()
def cross_entropy(model, x: np.ndarray, y: np.ndarray, batch_size: int) -> float:
    loader = dlo.make_loader(x, y, batch_size, False, np.full(len(y), -1, dtype=np.int64))
    loss_sum, n = 0.0, 0
    model.eval()
    for bx, by, _ in loader:
        logits = model(bx.to(dlo.device), mem_update=False)
        loss_sum += float(F.cross_entropy(logits, by.long().to(dlo.device), reduction="sum").item())
        n += len(by)
    return loss_sum / n


def run_subject(subject_id: int, args: argparse.Namespace, files: list[str]) -> dict:
    test_name = f"subject_{subject_id:02d}.npz"
    if test_name not in files:
        raise ValueError(f"Missing {test_name}")
    fold = files.index(test_name)
    dlo.set_seed(args.seed_base + fold)
    data_dir = Path(args.data_dir)
    train_files, val_files = dlo.split_train_val_by_subject_fixed(
        [name for name in files if name != test_name], args.val_ratio, 10_000 + fold
    )
    xtr, ytr, sidtr = dlo.collect_data_from_files(str(data_dir), train_files, args.seq_len, args.stride)
    xval, yval, sidval = dlo.collect_data_from_files(str(data_dir), val_files, args.seq_len, args.stride)
    xte, yte = dlo.preprocess_subject_npz(str(data_dir / test_name), args.seq_len, args.stride)
    mean, std = dlo.compute_normalization_stats(xtr)
    xtr, xval, xte = (dlo.apply_normalization(xtr, mean, std), dlo.apply_normalization(xval, mean, std),
                      dlo.apply_normalization(xte, mean, std))
    model = dlo.build_model(xtr.shape[2], xtr.shape[3], 2, architecture(), "current")
    model, best_val, _, _ = dlo.train_one_fold_online(
        dlo.make_loader(xtr, ytr, args.batch_size, True, sidtr),
        dlo.make_loader(xval, yval, args.batch_size, False, sidval), model,
        args.epochs, args.lr, args.weight_decay, args.patience, "current", "none",
    )
    baseline = cross_entropy(model, xte, yte, args.batch_size)
    channel_delta, band_delta = {}, {}
    for c, name in enumerate(CHANNELS):
        masked = xte.copy(); masked[:, :, c, :] = 0.0  # normalized training mean
        channel_delta[name] = cross_entropy(model, masked, yte, args.batch_size) - baseline
    for b, name in enumerate(BANDS):
        masked = xte.copy(); masked[:, :, :, b] = 0.0
        band_delta[name] = cross_entropy(model, masked, yte, args.batch_size) - baseline
    return {
        "subject_id": subject_id, "fold": fold, "test_subject": test_name,
        "n_test_windows": int(len(yte)), "baseline_cross_entropy": baseline,
        "best_validation_accuracy": float(best_val), "channel_delta_cross_entropy": channel_delta,
        "band_delta_cross_entropy": band_delta,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="All-fold DREAMER NeuroMem masking analysis.")
    p.add_argument("--data-dir", default="data/DREAMER/DREAMER_pre/valence")
    p.add_argument("--subjects", nargs="+", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=20)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed-base", type=int, default=20)
    p.add_argument("--val-ratio", type=float, default=.2)
    args = p.parse_args()
    output = ROOT / args.output; output.parent.mkdir(parents=True, exist_ok=True)
    dlo.set_runtime_device(args.cuda_device)
    files = sorted(path.name for path in Path(args.data_dir).glob("subject_*.npz"))
    records = []
    for subject_id in args.subjects:
        record = run_subject(subject_id, args, files)
        records.append(record)
        output.write_text(json.dumps({"protocol": "DREAMER valence LOSO; train-online/test-frozen NeuroMem; one-at-a-time masking to train mean; all test windows", "records": records}, indent=2), encoding="utf-8")
        print(f"[subject {subject_id:02d}] baseline CE={record['baseline_cross_entropy']:.4f} bands={record['band_delta_cross_entropy']}", flush=True)


if __name__ == "__main__":
    main()
