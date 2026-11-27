#!/usr/bin/env python3
"""Matched standard baselines for the primary SEED-VIG LOSO protocols.

The runner reuses the exact subject-level folds and train-only normalization
from ``seedvig_experiment.py``.  It reports a conventional bandpower SVM and
random forest alongside EEGNet, a temporal convolutional network (TCN), and a
token Transformer.  Classification uses the pre-specified PERCLOS threshold
of 0.50; regression predicts continuous PERCLOS.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from torch.utils.data import DataLoader

from seedvig_experiment import (
    SeedVIGDataset,
    build_split,
    classification_metrics,
    list_records,
    num_folds,
    regression_metrics,
    set_seed,
    summarize_metrics,
)


def pooled_features(x: np.ndarray) -> np.ndarray:
    """Static baseline representation: mean and standard deviation per channel-band."""
    return np.concatenate([x.mean(axis=1), x.std(axis=1)], axis=1).reshape(len(x), -1)


class EEGNetLite(nn.Module):
    """Compact EEGNet-style depthwise-separable spatio-temporal baseline."""
    def __init__(self, channels: int, bands: int, outputs: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(bands, 16, (1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, (channels, 1), groups=16, bias=False),
            nn.BatchNorm2d(32), nn.ELU(), nn.AvgPool2d((1, 2)), nn.Dropout(0.25),
            nn.Conv2d(32, 32, (1, 3), padding=(0, 1), groups=32, bias=False),
            nn.Conv2d(32, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Dropout(0.25),
        )
        self.head = nn.Linear(32, outputs)

    def forward(self, x):
        # B,T,C,F -> B,F,C,T
        return self.head(self.features(x.permute(0, 3, 2, 1)).flatten(1))


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        padding = dilation * 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation),
            nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation),
            nn.GELU(), nn.Dropout(0.2),
        )

    def forward(self, x):
        y = self.net(x)
        # Symmetric padding creates a short tail; crop to residual length.
        return x + y[..., : x.shape[-1]]


class TCNBaseline(nn.Module):
    def __init__(self, channels: int, bands: int, outputs: int):
        super().__init__()
        width = 64
        self.in_proj = nn.Conv1d(channels * bands, width, 1)
        self.blocks = nn.Sequential(TemporalBlock(width, 1), TemporalBlock(width, 2), TemporalBlock(width, 4))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(width, outputs))

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        return self.head(self.blocks(self.in_proj(x)))


class TransformerBaseline(nn.Module):
    def __init__(self, channels: int, bands: int, outputs: int, length: int):
        super().__init__()
        dim = 64
        self.embed = nn.Linear(channels * bands, dim)
        self.pos = nn.Parameter(torch.zeros(1, length, dim))
        layer = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=128, dropout=0.2,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, outputs))

    def forward(self, x):
        z = self.embed(x.flatten(2)) + self.pos[:, : x.shape[1]]
        return self.head(self.encoder(z).mean(1))


def build_deep(method: str, channels: int, bands: int, task: str, length: int, device):
    outputs = 2 if task == "classification" else 1
    cls = {"eegnet": EEGNetLite, "tcn": TCNBaseline, "transformer": TransformerBaseline}[method]
    model = cls(channels, bands, outputs) if method != "transformer" else cls(channels, bands, outputs, length)
    return model.to(device)


def evaluate_deep(model, loader, task, device):
    model.eval(); truth=[]; prediction=[]; probability=[]
    with torch.no_grad():
        for x, y, _ in loader:
            out = model(x.float().to(device))
            truth.extend(y.numpy().tolist())
            if task == "classification":
                probability.extend(torch.softmax(out, 1)[:, 1].cpu().numpy().tolist())
                prediction.extend(out.argmax(1).cpu().numpy().tolist())
            else:
                prediction.extend(out.squeeze(1).cpu().numpy().tolist())
    if task == "classification":
        return classification_metrics(truth, prediction, probability)
    return regression_metrics(truth, prediction)


def fit_deep(method, split, args, device):
    xtr, ytr, _, _ = split["train"]; xval, yval, _, _ = split["val"]; xte, yte, sidte, _ = split["test"]
    model = build_deep(method, xtr.shape[2], xtr.shape[3], args.task, xtr.shape[1], device)
    train = DataLoader(SeedVIGDataset(xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val = DataLoader(SeedVIGDataset(xval, yval), batch_size=args.batch_size, shuffle=False)
    test = DataLoader(SeedVIGDataset(xte, yte, sidte), batch_size=args.batch_size, shuffle=False)
    counts = np.bincount(ytr.astype(int), minlength=2) if args.task == "classification" else None
    if counts is None:
        criterion = nn.MSELoss()
    else:
        weight = counts.sum() / np.maximum(counts, 1)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_score, stale = None, -np.inf, 0
    for _ in range(args.epochs):
        model.train()
        for x, y, _ in train:
            out = model(x.float().to(device))
            target = y.long().to(device) if args.task == "classification" else y.float().to(device)
            loss = criterion(out if args.task == "classification" else out.squeeze(1), target)
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0); optimizer.step()
        metrics = evaluate_deep(model, val, args.task, device)
        score = metrics["auroc"] if args.task == "classification" and not math.isnan(metrics["auroc"]) else (metrics["bal_acc"] if args.task == "classification" else -metrics["rmse"])
        if score > best_score + 1e-6:
            best_score, stale = score, 0
            best = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best)
    return evaluate_deep(model, test, args.task, device), {"selection_score": float(best_score)}


def fit_classical(method, split, task):
    xtr, ytr, _, _ = split["train"]; xval, yval, _, _ = split["val"]; xte, yte, _, _ = split["test"]
    tr, va, te = (pooled_features(x) for x in (xtr, xval, xte))
    candidates = [0.1, 1.0, 10.0] if method == "svm" else [200, 400]
    best, best_score, selected = None, -np.inf, None
    for value in candidates:
        if task == "classification":
            estimator = SVC(C=value, kernel="rbf", class_weight="balanced", probability=True, random_state=20) if method == "svm" else RandomForestClassifier(n_estimators=value, class_weight="balanced", min_samples_leaf=2, n_jobs=8, random_state=20)
        else:
            estimator = SVR(C=value, kernel="rbf") if method == "svm" else RandomForestRegressor(n_estimators=value, min_samples_leaf=2, n_jobs=8, random_state=20)
        model = make_pipeline(StandardScaler(), estimator) if method == "svm" else estimator
        model.fit(tr, ytr)
        if task == "classification":
            p = model.predict_proba(va)[:, 1]; m = classification_metrics(yval, (p >= 0.5).astype(int), p); score = m["auroc"]
        else:
            m = regression_metrics(yval, model.predict(va)); score = -m["rmse"]
        if score > best_score:
            best, best_score, selected = model, score, value
    if task == "classification":
        p = best.predict_proba(te)[:, 1]
        result = classification_metrics(yte, (p >= 0.5).astype(int), p)
    else:
        result = regression_metrics(yte, best.predict(te))
    return result, {"selected": selected, "selection_score": float(best_score)}


def run_method(method, args, device, records, subject_ids):
    folds=[]
    for fold in range(num_folds("loso_subject", records)):
        set_seed(args.seed + fold)
        split = build_split(records, subject_ids, args.feature_key, args.seq_len, args.stride,
                            args.task, args.threshold, "loso_subject", fold, args.seed)
        if split is None:
            continue
        metrics, selection = (fit_classical(method, split, args.task) if method in {"svm", "rf"}
                              else fit_deep(method, split, args, device))
        folds.append({"fold": fold, "test_subject": split["split"]["test_subject"], "test_metrics": metrics, "selection": selection})
        print(f"[{args.task}/{method}] fold={fold:02d} {metrics}", flush=True)
    keys = list(folds[0]["test_metrics"]) if folds else []
    return {"dataset":"SEED-VIG", "task":args.task, "method":method,
            "protocol":"subject_level_LOSO; train-only normalization; fixed seed 20",
            "threshold":args.threshold if args.task == "classification" else None,
            "folds":folds,
            "test_metrics":{key:summarize_metrics([f["test_metrics"] for f in folds], key) for key in keys}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task", choices=["classification","regression"], required=True)
    p.add_argument("--methods", nargs="+", default=["svm","rf","eegnet","tcn","transformer"])
    p.add_argument("--base-dir", default="data/SEED-VIG")
    p.add_argument("--feature-dir", default="EEG_Feature_5Bands"); p.add_argument("--feature-key", default="de_LDS")
    p.add_argument("--seq-len", type=int, default=20); p.add_argument("--stride", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.50); p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=7); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20); p.add_argument("--out-dir", default="runs/seedvig_standard_baselines_20260819")
    args=p.parse_args(); set_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records=list_records(args.base_dir,args.feature_dir)
    subject_ids={sid:i for i,sid in enumerate(sorted({r.subject_id for r in records},key=lambda x:int(x)))}
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    for method in args.methods:
        result=run_method(method,args,device,records,subject_ids)
        path=out/f"seedvig_{args.task}_loso_{method}.json"; path.write_text(json.dumps(result,indent=2))
        print(f"saved {path}",flush=True)


if __name__ == "__main__":
    main()
