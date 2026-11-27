"""Fair current-Memory few-shot personalization on prepared DREAMER data.

Both EmT and Online Memory use the same subject-LOSO split, train-only
normalization, sequential base training, calibration samples, trainable scope,
and optimization schedule. Memory writes occur only while pretraining on source
subjects; the bank remains read-only during target-subject calibration/testing.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import dreamer_online_loso as dlo
from EmT import EmT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fixed_arch() -> dict:
    return {
        "K": 2, "num_head": 8, "dim_head": 16, "hidden_graph": 32,
        "dropout": 0.25, "encoder_type": "Cheby", "mem_size": 32,
        "mem_lam": 0.6, "mem_write_tau": 0.25, "mem_p_ratio": 0.25,
        "mem_topk": 8, "mem_temperature": 1.0, "read_sim_tau": 0.30,
        "importance_mode": "delta", "importance_norm": "batch",
        "imp_alpha": 1.0, "write_max_per_step": 1,
        "class_balanced_mem": True, "subject_balanced_mem": True,
        "site_balanced_mem": False, "balance_strength": 0.05,
        "transition_write": False, "transition_ema_alpha": 0.3,
    }


def build_emt(channels: int, features: int, device: torch.device) -> nn.Module:
    cfg = fixed_arch()
    return EmT(layers_graph=[1, 2], layers_transformer=4, num_adj=2,
               num_chan=channels, num_feature=features, hidden_graph=cfg["hidden_graph"],
               K=cfg["K"], num_head=cfg["num_head"], dim_head=cfg["dim_head"],
               dropout=cfg["dropout"], num_class=2, alpha=0.25,
               graph2token="Linear", encoder_type=cfg["encoder_type"]).to(device)


def make_loader(x, y, sid, batch_size: int, shuffle: bool) -> DataLoader:
    return dlo.make_loader(x, y, batch_size=batch_size, shuffle=shuffle, subject_ids=sid)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, is_memory: bool, device: torch.device) -> dict:
    model.eval()
    labels, preds, scores = [], [], []
    for x, y, sid in loader:
        x, y, sid = x.to(device), y.to(device), sid.to(device)
        logits = model(x, mem_update=False, subject_ids=sid) if is_memory else model(x)
        labels.append(y.cpu().numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        scores.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return dlo.compute_binary_metrics(np.concatenate(labels), np.concatenate(preds), np.concatenate(scores))


def train_base(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, is_memory: bool,
               device: torch.device, args) -> tuple[dict, dict]:
    if is_memory:
        model.reset_memory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss().to(device)
    best_state, best_metrics, best_acc, bad = None, None, -1.0, 0
    for _epoch in range(args.pretrain_epochs):
        model.train()
        for x, y, sid in train_loader:
            x, y, sid = x.to(device), y.to(device), sid.to(device)
            logits = model(x, mem_update=True, write_labels=y, subject_ids=sid) if is_memory else model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_metrics = evaluate(model, val_loader, is_memory, device)
        if val_metrics["acc"] > best_acc:
            best_state, best_metrics, best_acc, bad = copy.deepcopy(model.state_dict()), val_metrics, val_metrics["acc"], 0
        else:
            bad += 1
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    return copy.deepcopy(model.state_dict()), best_metrics


def finetune(model: nn.Module, loader: DataLoader, is_memory: bool, device: torch.device, args) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = (
            name.startswith("cls") or name.startswith("MLP") or name.startswith("transformer.layers.3")
        )
        if is_memory and name.startswith("memory"):
            parameter.requires_grad = False
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.finetune_lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss().to(device)
    for _epoch in range(args.finetune_epochs):
        model.train()
        for x, y, sid in loader:
            x, y, sid = x.to(device), y.to(device), sid.to(device)
            logits = model(x, mem_update=False, subject_ids=sid) if is_memory else model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def sample_kshot(y: np.ndarray, k: int, seed: int, guard_radius: int):
    if k == 0:
        return np.empty((0,), dtype=np.int64), np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    calibration = []
    for cls in (0, 1):
        candidates = np.flatnonzero(y == cls)
        if len(candidates) < k:
            return None
        calibration.extend(rng.choice(candidates, size=k, replace=False).tolist())
    calibration = np.array(sorted(calibration), dtype=np.int64)
    keep = np.ones(len(y), dtype=bool)
    for index in calibration:
        keep[max(0, index - guard_radius):min(len(y), index + guard_radius + 1)] = False
    test = np.flatnonzero(keep).astype(np.int64)
    return (calibration, test) if len(test) else None


def load_fold(data_dir: Path, files: list[Path], test_file: Path, fold: int, args):
    train_files, val_files = dlo.split_train_val_by_subject_fixed(
        [path.name for path in files if path != test_file], args.val_ratio, 10_000 + fold
    )
    x_train, y_train, sid_train = dlo.collect_data_from_files(str(data_dir), train_files, args.seq_len, args.stride)
    x_val, y_val, sid_val = dlo.collect_data_from_files(str(data_dir), val_files, args.seq_len, args.stride)
    x_target, y_target = dlo.preprocess_subject_npz(str(test_file), args.seq_len, args.stride)
    if x_train is None or x_val is None or x_target is None:
        return None
    mean, std = dlo.compute_normalization_stats(x_train)
    x_train = dlo.apply_normalization(x_train, mean, std)
    x_val = dlo.apply_normalization(x_val, mean, std)
    x_target = dlo.apply_normalization(x_target, mean, std)
    target_sid = np.full(len(y_target), fold, dtype=np.int64)
    return x_train, y_train, sid_train, x_val, y_val, sid_val, x_target, y_target, target_sid, train_files, val_files


def summarize(records: list[dict]) -> list[dict]:
    rows = []
    for dimension in sorted({record["dimension"] for record in records}):
        for k in sorted({record["K"] for record in records if record["dimension"] == dimension}):
            for method in ("EmT_finetune", "OnlineMemory_frozen"):
                values = [record["metrics"] for record in records if record["dimension"] == dimension and record["K"] == k and record["method"] == method]
                if not values:
                    continue
                rows.append({"dimension": dimension, "K": k, "method": method, "n": len(values),
                             **{metric: {"mean": float(np.nanmean([v[metric] for v in values])),
                                          "std": float(np.nanstd([v[metric] for v in values], ddof=1)) if len(values) > 1 else 0.0}
                                for metric in ("acc", "bal_acc", "macro_f1", "auroc")}})
    return rows


def run_dimension(dimension: str, args, device: torch.device, all_records: list[dict], output_path: Path) -> None:
    data_dir = Path(args.base_dir) / dimension
    files = sorted(data_dir.glob("subject_*.npz"))
    if args.max_subjects:
        files = files[:args.max_subjects]
    for fold, test_file in enumerate(files):
        set_seed(args.seed_base + fold)
        loaded = load_fold(data_dir, files, test_file, fold, args)
        if loaded is None:
            continue
        xtr, ytr, sidtr, xval, yval, sidval, xtarget, ytarget, sidtarget, train_files, val_files = loaded
        train_loader = make_loader(xtr, ytr, sidtr, args.batch_size, shuffle=False)
        val_loader = make_loader(xval, yval, sidval, args.batch_size, shuffle=False)
        emt_state, emt_val = train_base(build_emt(xtr.shape[2], xtr.shape[3], device), train_loader, val_loader, False, device, args)
        memory_state, memory_val = train_base(dlo.build_model(xtr.shape[2], xtr.shape[3], 2, fixed_arch(), "current"), train_loader, val_loader, True, device, args)
        for k in args.k_values:
            for repeat in ([0] if k == 0 else range(args.repeats)):
                sample = sample_kshot(ytarget, k, args.seed_base + fold * 10000 + k * 100 + repeat, args.guard_radius)
                if sample is None:
                    continue
                cal_idx, test_idx = sample
                for method, is_memory, state in (("EmT_finetune", False, emt_state), ("OnlineMemory_frozen", True, memory_state)):
                    model = dlo.build_model(xtr.shape[2], xtr.shape[3], 2, fixed_arch(), "current") if is_memory else build_emt(xtr.shape[2], xtr.shape[3], device)
                    model.load_state_dict(state)
                    if k:
                        finetune(model, make_loader(xtarget[cal_idx], ytarget[cal_idx], sidtarget[cal_idx], min(args.finetune_batch_size, len(cal_idx)), False), is_memory, device, args)
                    metrics = evaluate(model, make_loader(xtarget[test_idx], ytarget[test_idx], sidtarget[test_idx], args.batch_size, False), is_memory, device)
                    all_records.append({"dimension": dimension, "fold": fold, "test_subject": test_file.name, "K": k, "repeat": repeat,
                                        "method": method, "n_calibration": int(len(cal_idx)), "n_test": int(len(test_idx)), "metrics": metrics})
        payload = {"dataset": "DREAMER", "dimension": dimension, "protocol": {"split": "subject_LOSO", "memory_impl": "current", "train_shuffle": False, "memory_update_during_calibration": False, "k_values": args.k_values, "repeats": args.repeats},
                   "records": [r for r in all_records if r["dimension"] == dimension], "summary": summarize([r for r in all_records if r["dimension"] == dimension]),
                   "last_completed_fold": fold, "fold_meta": {"test_subject": test_file.name, "train_subjects": train_files, "val_subjects": val_files, "emt_val": emt_val, "memory_val": memory_val}}
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[{dimension}] completed fold={fold:02d} subject={test_file.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair current-Memory DREAMER few-shot personalization.")
    parser.add_argument("--base_dir", default="data/DREAMER/DREAMER_pre")
    parser.add_argument("--out_dir", default="runs/dreamer_fewshot_current")
    parser.add_argument("--dimensions", nargs="+", default=["valence", "arousal", "dominance"])
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--k_values", type=int, nargs="+", default=[0, 1, 3, 5, 10])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--guard_radius", type=int, default=2)
    parser.add_argument("--pretrain_epochs", type=int, default=50)
    parser.add_argument("--finetune_epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--finetune_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--finetune_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--max_subjects", type=int)
    args = parser.parse_args()
    dlo.set_runtime_device(args.cuda_device)
    device = dlo.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for dimension in args.dimensions:
        run_dimension(dimension, args, device, records, out_dir / f"dreamer_{dimension}_fewshot_current.json")
    (out_dir / "summary.json").write_text(json.dumps({"records": records, "summary": summarize(records)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
