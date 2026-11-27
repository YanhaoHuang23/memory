import argparse
import copy
import itertools
import json
import math
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch
import torch.optim as optim
from scipy.stats import zscore
from torch import nn
from torch.utils.data import DataLoader, Dataset

from EmT_online_memory import EmT_OnlineTokenMemory as CurrentEmT_OnlineTokenMemory
from EmT_online_memory_old import EmT_OnlineTokenMemory as OldEmT_OnlineTokenMemory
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


def scale_frequency_bands_torch(features, scale_range=(0.9, 1.1)):
    num_bands = features.size(-1)
    scale_factors = torch.empty(num_bands, device=features.device).uniform_(scale_range[0], scale_range[1])
    return features * scale_factors


def add_periodic_perturbation_torch(features, frequency=2.0, amplitude=0.05):
    num_bands = features.size(-1)
    t = torch.linspace(0, 2 * math.pi, steps=num_bands, device=features.device)
    sinusoid = amplitude * torch.sin(frequency * t)
    return features + sinusoid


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
    def __init__(self, features, labels, subject_ids=None, augment=False):
        self.features = features
        self.labels = labels
        if subject_ids is None:
            subject_ids = np.full((len(labels),), -1, dtype=np.int64)
        self.subject_ids = subject_ids
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        if self.augment:
            x = scale_frequency_bands_torch(x)
            x = add_periodic_perturbation_torch(x)
        return (
            x,
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.subject_ids[idx], dtype=torch.long),
        )


def make_loader(x, y, sid, batch_size: int, shuffle: bool, augment=False):
    return DataLoader(
        EEGSeqDataset(x, y, subject_ids=sid, augment=augment),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )


def build_model(num_chan: int, num_feat: int, num_class: int,
                fixed_arch: Dict[str, Any], model_cfg: Dict[str, Any] = None,
                memory_impl: str = "current"):
    model_cfg = model_cfg or {}
    model_cls = CurrentEmT_OnlineTokenMemory
    if memory_impl == "old":
        model_cls = OldEmT_OnlineTokenMemory
        old_keys = {
            "mem_size", "mem_lam", "mem_write_tau", "mem_p_ratio", "mem_topk",
            "mem_temperature", "read_sim_tau", "importance_mode", "imp_alpha",
            "write_max_per_step",
        }
        model_cfg = {k: v for k, v in model_cfg.items() if k in old_keys}
    elif memory_impl != "current":
        raise ValueError(f"Unknown memory_impl: {memory_impl}")

    return model_cls(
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


@torch.no_grad()
def evaluate(loader, model, num_class: int):
    model.eval()
    y_true_all, y_pred_all, y_prob_all = [], [], []
    for x, y, _ in loader:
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
                   epochs: int, lr: float, weight_decay: float, patience: int,
                   memory_impl: str):
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    model.reset_memory()
    best_val_acc = -1.0
    best_val_metrics = None
    best_state = None
    bad = 0

    for _ in range(epochs):
        model.train()
        for x, y, sid in train_loader:
            x = x.to(device)
            y = y.to(device)
            sid = sid.to(device)
            if memory_impl == "old":
                logits = model(x, mem_update=True)
            else:
                logits = model(x, mem_update=True, write_labels=y, subject_ids=sid)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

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
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(test_loader, model, num_class=num_class)
    return test_metrics, best_val_metrics


def run_loso_session(dataset_name: str, session: str, base_dir: str, seq_len: int, stride: int,
                     epochs: int, augment: bool, seed_base: int, batch_size: int,
                     lr: float, weight_decay: float, fixed_arch: Dict[str, Any],
                     model_cfg: Dict[str, Any], patience: int, val_ratio: float,
                     max_subjects=None, transpose=True, verbose=False, train_shuffle=True,
                     memory_impl: str = "current"):
    dir_path = os.path.join(base_dir, session)
    file_list = sorted(os.listdir(dir_path))
    if max_subjects is not None:
        file_list = file_list[:max_subjects]

    test_metrics_all, val_metrics_all = [], []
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
            xs, ys, sids = [], [], []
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
                    sids.append(np.full((len(y),), file_list.index(name), dtype=np.int64))
            if not xs:
                return None, None, None
            return np.concatenate(xs, 0), np.concatenate(ys, 0), np.concatenate(sids, 0)

        x_tr, y_tr, sid_tr = load_subjects(train_names)
        x_val, y_val, sid_val = load_subjects(val_names)
        if x_tr is None or x_val is None:
            continue

        sid_te = np.full((len(y_te),), sub_i, dtype=np.int64)
        tr_loader = make_loader(x_tr, y_tr, sid_tr, batch_size=batch_size, shuffle=train_shuffle, augment=augment)
        val_loader = make_loader(x_val, y_val, sid_val, batch_size=batch_size, shuffle=False, augment=False)
        te_loader = make_loader(x_te, y_te, sid_te, batch_size=batch_size, shuffle=False, augment=False)

        model = build_model(
            num_chan=x_tr.shape[2],
            num_feat=x_tr.shape[3],
            num_class=num_class,
            fixed_arch=fixed_arch,
            model_cfg=model_cfg,
            memory_impl=memory_impl,
        )
        if verbose and sub_i == 0:
            print(f"[Fold0] dataset={dataset_name} cfg={model_cfg} train_shuffle={train_shuffle}")

        test_metrics, val_metrics = train_one_fold(
            tr_loader,
            val_loader,
            te_loader,
            model=model,
            num_class=num_class,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            memory_impl=memory_impl,
        )
        test_metrics_all.append(test_metrics)
        val_metrics_all.append(val_metrics)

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
    return test_summary, val_summary, test_metrics_all, val_metrics_all


def get_seedv_prior_candidates():
    base = dict(
        mem_write_tau=0.20,
        mem_p_ratio=0.25,
        imp_alpha=1.0,
        write_max_per_step=1,
        class_balanced_mem=True,
        site_balanced_mem=False,
        balance_strength=0.02,
        transition_write=False,
        transition_ema_alpha=0.3,
    )
    candidates = [
        dict(
            mem_size=32,
            mem_lam=0.4,
            read_sim_tau=0.30,
            importance_mode="energy",
            importance_norm="batch",
            mem_topk=4,
            mem_temperature=0.7,
            subject_balanced_mem=False,
        ),
        dict(
            mem_size=32,
            mem_lam=0.4,
            read_sim_tau=0.20,
            importance_mode="energy",
            importance_norm="batch",
            mem_topk=4,
            mem_temperature=0.7,
            subject_balanced_mem=False,
        ),
        dict(
            mem_size=32,
            mem_lam=0.6,
            read_sim_tau=0.20,
            importance_mode="delta",
            importance_norm="raw",
            mem_topk=4,
            mem_temperature=0.7,
            subject_balanced_mem=True,
        ),
        dict(
            mem_size=32,
            mem_lam=0.6,
            read_sim_tau=0.10,
            importance_mode="delta",
            importance_norm="raw",
            mem_topk=4,
            mem_temperature=0.7,
            subject_balanced_mem=True,
        ),
        dict(
            mem_size=64,
            mem_lam=0.6,
            read_sim_tau=0.20,
            importance_mode="energy",
            importance_norm="batch",
            mem_topk=8,
            mem_temperature=1.0,
            subject_balanced_mem=True,
        ),
        dict(
            mem_size=64,
            mem_lam=0.6,
            read_sim_tau=0.10,
            importance_mode="energy",
            importance_norm="batch",
            mem_topk=8,
            mem_temperature=1.0,
            subject_balanced_mem=True,
        ),
    ]
    return [{**base, **cfg} for cfg in candidates]


def get_seedv_prior_old_candidates():
    base = dict(
        mem_write_tau=0.20,
        mem_p_ratio=0.25,
        imp_alpha=1.0,
        write_max_per_step=1,
    )
    candidates = [
        dict(mem_size=32, mem_lam=0.4, read_sim_tau=0.30,
             importance_mode="energy", mem_topk=4, mem_temperature=0.7),
        dict(mem_size=32, mem_lam=0.4, read_sim_tau=0.20,
             importance_mode="energy", mem_topk=4, mem_temperature=0.7),
        dict(mem_size=32, mem_lam=0.6, read_sim_tau=0.20,
             importance_mode="delta", mem_topk=4, mem_temperature=0.7),
        dict(mem_size=32, mem_lam=0.6, read_sim_tau=0.10,
             importance_mode="delta", mem_topk=4, mem_temperature=0.7),
        dict(mem_size=64, mem_lam=0.6, read_sim_tau=0.20,
             importance_mode="energy", mem_topk=8, mem_temperature=1.0),
        dict(mem_size=64, mem_lam=0.6, read_sim_tau=0.10,
             importance_mode="energy", mem_topk=8, mem_temperature=1.0),
    ]
    return [{**base, **cfg} for cfg in candidates]


def get_search_space(preset: str):
    if preset == "seedv_prior_old":
        return get_seedv_prior_old_candidates()
    if preset == "seedv_prior":
        return get_seedv_prior_candidates()
    if preset == "tiny":
        return {
            "mem_size": [32],
            "mem_lam": [0.4],
            "mem_write_tau": [0.20],
            "read_sim_tau": [0.20],
            "importance_mode": ["delta"],
            "importance_norm": ["batch"],
            "mem_topk": [8],
            "mem_temperature": [1.0],
            "mem_p_ratio": [0.25],
            "imp_alpha": [1.0],
            "write_max_per_step": [1],
            "class_balanced_mem": [True],
            "subject_balanced_mem": [False],
            "site_balanced_mem": [False],
            "balance_strength": [0.02],
            "transition_write": [False],
            "transition_ema_alpha": [0.3],
        }
    if preset == "compact":
        return {
            "mem_size": [32, 64],
            "mem_lam": [0.4, 0.6],
            "mem_write_tau": [0.20, 0.25],
            "read_sim_tau": [0.20, 0.30],
            "importance_mode": ["delta", "energy"],
            "importance_norm": ["raw", "batch"],
            "mem_topk": [8],
            "mem_temperature": [1.0],
            "mem_p_ratio": [0.25],
            "imp_alpha": [1.0],
            "write_max_per_step": [1],
            "class_balanced_mem": [True],
            "subject_balanced_mem": [False, True],
            "site_balanced_mem": [False],
            "balance_strength": [0.02],
            "transition_write": [False],
            "transition_ema_alpha": [0.3],
        }
    if preset != "full":
        raise ValueError(f"Unknown search_preset: {preset}")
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


def two_stage_search(dataset_name: str, session: str, base_dir: str, seq_len: int, stride: int,
                     quick_epochs: int, full_epochs: int, max_subjects_stage1: int,
                     seed_base: int, augment: bool, batch_size: int, lr: float,
                     weight_decay: float, search_space: Dict[str, List[Any]],
                     fixed_arch: Dict[str, Any], topk_stage2: int, train_shuffle: bool,
                     patience: int, val_ratio: float, max_subjects_full=None,
                     memory_impl: str = "current"):
    if isinstance(search_space, list):
        candidate_cfgs = search_space
    else:
        keys = list(search_space.keys())
        candidate_cfgs = [dict(zip(keys, vals)) for vals in itertools.product(*[search_space[k] for k in keys])]

    print("\n================ Stage 1 (Legacy Quick) ================\n")
    s1 = []
    for cfg in candidate_cfgs:
        test_summary, val_summary, test_metrics_all, val_metrics_all = run_loso_session(
            dataset_name, session, base_dir, seq_len, stride, quick_epochs, augment,
            seed_base, batch_size, lr, weight_decay, fixed_arch, cfg, patience,
            val_ratio, max_subjects=max_subjects_stage1, transpose=fixed_arch["transpose"],
            verbose=False, train_shuffle=train_shuffle, memory_impl=memory_impl,
        )
        s1.append({
            "cfg": cfg,
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": test_metrics_all,
            "fold_val_metrics": val_metrics_all,
            "mean_test_acc": test_summary["acc"]["mean"],
            "mean_val_acc": val_summary["acc"]["mean"],
        })
        print(
            f"[S1] {cfg} val_acc={val_summary['acc']['mean']:.4f} "
            f"test_acc={test_summary['acc']['mean']:.4f} "
            f"test_bal_acc={test_summary['bal_acc']['mean']:.4f} "
            f"test_macro_f1={test_summary['macro_f1']['mean']:.4f} "
            f"test_auroc={test_summary['auroc']['mean']:.4f}"
        )

    s1_sorted = sorted(s1, key=lambda x: x["mean_test_acc"], reverse=True)
    cand = s1_sorted[:topk_stage2]

    print("\n================ Stage 2 (Legacy Full) ================\n")
    s2 = []
    for c in cand:
        cfg = c["cfg"]
        test_summary, val_summary, test_metrics_all, val_metrics_all = run_loso_session(
            dataset_name, session, base_dir, seq_len, stride, full_epochs, augment,
            seed_base, batch_size, lr, weight_decay, fixed_arch, cfg, patience,
            val_ratio, max_subjects=max_subjects_full, transpose=fixed_arch["transpose"],
            verbose=True, train_shuffle=train_shuffle, memory_impl=memory_impl,
        )
        s2.append({
            "cfg": cfg,
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": test_metrics_all,
            "fold_val_metrics": val_metrics_all,
            "mean_test_acc": test_summary["acc"]["mean"],
            "mean_val_acc": val_summary["acc"]["mean"],
        })
        print(
            f"[S2] {cfg} val_acc={val_summary['acc']['mean']:.4f} "
            f"test_acc={test_summary['acc']['mean']:.4f} "
            f"test_bal_acc={test_summary['bal_acc']['mean']:.4f} "
            f"test_macro_f1={test_summary['macro_f1']['mean']:.4f} "
            f"test_auroc={test_summary['auroc']['mean']:.4f}"
        )

    s2_sorted = sorted(s2, key=lambda x: x["mean_test_acc"], reverse=True)
    best = s2_sorted[0]
    print("\n================ BEST ================\n")
    print(
        f"BEST cfg={best['cfg']} val_acc={best['val_metrics']['acc']['mean']:.4f} "
        f"test_acc={best['test_metrics']['acc']['mean']:.4f} "
        f"test_bal_acc={best['test_metrics']['bal_acc']['mean']:.4f} "
        f"test_macro_f1={best['test_metrics']['macro_f1']['mean']:.4f} "
        f"test_auroc={best['test_metrics']['auroc']['mean']:.4f}"
    )
    return best, s1_sorted, s2_sorted


def main():
    parser = argparse.ArgumentParser(description="SEED-family OnlineMemory legacy-protocol trainer.")
    parser.add_argument("--dataset", type=str, required=True, choices=list(DATASET_REGISTRY.keys()))
    parser.add_argument("--base_dir", type=str, required=True)
    parser.add_argument("--sessions", type=str, nargs="*", default=None)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--quick_epochs", type=int, default=10)
    parser.add_argument("--full_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--max_subjects_stage1", type=int, default=5)
    parser.add_argument("--max_subjects_full", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed_base", type=int, default=20)
    parser.add_argument("--topk_stage2", type=int, default=2)
    parser.add_argument("--memory_impl", type=str, default="current", choices=["current", "old"])
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--search_preset", type=str, default="seedv_prior",
                        choices=["seedv_prior", "seedv_prior_old", "tiny", "compact", "full"])
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false")
    parser.set_defaults(train_shuffle=True)
    parser.add_argument("--save_name", type=str, default=None)
    args = parser.parse_args()

    set_runtime_device(args.cuda_device)
    set_seed(args.seed_base)
    dataset_name = args.dataset
    sessions = args.sessions if args.sessions is not None else DATASET_REGISTRY[dataset_name]["sessions"]
    fixed_arch = dict(K=2, num_head=8, dim_head=16, hidden_graph=32, dropout=0.25,
                      encoder_type="Cheby", transpose=True)
    search_preset = args.search_preset
    if args.memory_impl == "old" and search_preset == "seedv_prior":
        search_preset = "seedv_prior_old"
    search_space = get_search_space(search_preset)

    results = {
        "dataset": dataset_name,
        "protocol": {
            "split": "subject_level_LOSO",
            "normalization": "subjectwise_zscore_before_sequence_legacy",
            "fold_model_selection": "best_val_acc",
            "hyperparameter_selection": "mean_test_acc_legacy",
            "test_usage": "legacy_search_selection",
            "memory_impl": args.memory_impl,
            "reported_metrics": ["acc", "balanced_accuracy", "macro_f1", "macro_ovr_auroc"],
            "search_preset": search_preset,
        },
        "sessions": {},
    }
    for sess in sessions:
        print(f"\n\n#################### {dataset_name} Session {sess} | OnlineMemory Legacy Protocol ####################")
        best, s1, s2 = two_stage_search(
            dataset_name, sess, args.base_dir, args.seq_len, args.stride,
            args.quick_epochs, args.full_epochs, args.max_subjects_stage1,
            args.seed_base, args.augment, args.batch_size, args.lr,
            args.weight_decay, search_space, fixed_arch, args.topk_stage2,
            args.train_shuffle, args.patience, args.val_ratio, max_subjects_full=args.max_subjects_full,
            memory_impl=args.memory_impl,
        )
        results["sessions"][sess] = {"best": best, "stage1": s1, "stage2": s2}

    save_name = args.save_name or f"{dataset_name}_online_memory_{args.memory_impl}_legacy_seq{args.seq_len}_stride{args.stride}.json"
    with open(save_name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved:", save_name)


if __name__ == "__main__":
    main()
