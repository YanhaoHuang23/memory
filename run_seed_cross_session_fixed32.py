import argparse
import copy
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch import nn

import seed_online_memory_legacy_protocol as memory_legacy
import seed_original_emt_legacy_protocol as original_legacy
from seed_family_trainer import DATASET_REGISTRY, summarize_metric


CUDA_TRAMPOLINE = (
    "import runpy, sys, torch; "
    "print('cuda_prewarm', torch.cuda.is_available(), torch.cuda.device_count()); "
    "script=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(script, run_name='__main__')"
)


@dataclass(frozen=True)
class FileRecord:
    session: str
    name: str
    path: str
    subject_id: int


@dataclass(frozen=True)
class Job:
    name: str
    cmd: List[str]
    log_path: Path


def python_script_cmd(python_exe: str, script: str) -> List[str]:
    return [python_exe, "-c", CUDA_TRAMPOLINE, script]


def set_all_devices(cuda_device: int) -> None:
    original_legacy.set_runtime_device(cuda_device)
    memory_legacy.set_runtime_device(cuda_device)


def set_all_seeds(seed: int) -> None:
    original_legacy.set_seed(seed)
    memory_legacy.set_seed(seed)


def list_session_records(base_dir: str, sessions: Sequence[str], max_subjects: Optional[int]) -> Dict[str, List[FileRecord]]:
    subject_to_id: Dict[str, int] = {}
    out: Dict[str, List[FileRecord]] = {}
    for session in sessions:
        dir_path = os.path.join(base_dir, str(session))
        file_list = sorted(os.listdir(dir_path))
        if max_subjects is not None:
            file_list = file_list[:max_subjects]
        records = []
        for name in file_list:
            subject_key = os.path.splitext(name)[0].split("_")[0]
            if subject_key not in subject_to_id:
                subject_to_id[subject_key] = len(subject_to_id)
            records.append(
                FileRecord(
                    session=str(session),
                    name=name,
                    path=os.path.join(dir_path, name),
                    subject_id=subject_to_id[subject_key],
                )
            )
        out[str(session)] = records
    return out


def split_source_records(records: List[FileRecord], val_ratio: float, seed: int) -> Tuple[List[FileRecord], List[FileRecord]]:
    candidates = records[:]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    n_val = max(1, int(round(len(candidates) * val_ratio)))
    n_val = min(n_val, len(candidates) - 1)
    val_records = sorted(candidates[:n_val], key=lambda r: (r.session, r.name))
    train_records = sorted(candidates[n_val:], key=lambda r: (r.session, r.name))
    return train_records, val_records


def load_original_records(records: Sequence[FileRecord], dataset_name: str, seq_len: int, stride: int, transpose: bool):
    xs, ys = [], []
    for record in records:
        x, y = original_legacy.preprocess_subject(
            record.path,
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
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def load_memory_records(records: Sequence[FileRecord], dataset_name: str, seq_len: int, stride: int, transpose: bool):
    xs, ys, sids = [], [], []
    for record in records:
        x, y = memory_legacy.preprocess_subject(
            record.path,
            dataset_name=dataset_name,
            seq_len=seq_len,
            stride=stride,
            transpose=transpose,
        )
        if x is not None:
            xs.append(x)
            ys.append(y)
            sids.append(np.full((len(y),), record.subject_id, dtype=np.int64))
    if not xs:
        return None, None, None
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(sids, axis=0)


@torch.no_grad()
def evaluate_original(loader, model, num_class: int):
    return original_legacy.evaluate(loader, model, num_class=num_class)


def train_original_fold(train_loader, val_loader, test_loader, model, num_class: int,
                        epochs: int, lr: float, weight_decay: float, patience: int):
    criterion = nn.CrossEntropyLoss().to(original_legacy.device)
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
            x = x.to(original_legacy.device)
            y = y.to(original_legacy.device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = y.numel()
            total += bs
            total_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == y).sum().item()

        val_metrics = evaluate_original(val_loader, model, num_class=num_class)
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
            "train_loss": float(total_loss / total) if total else 0.0,
            "train_acc": float(correct / total) if total else 0.0,
            "val_acc": float(val_metrics["acc"]),
            "val_bal_acc": float(val_metrics["bal_acc"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_auroc": float(val_metrics["auroc"]),
        })
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return evaluate_original(test_loader, model, num_class=num_class), best_val_metrics, history


def run_original_cross_session(
    dataset_name: str,
    base_dir: str,
    sessions: Sequence[str],
    seq_len: int,
    stride: int,
    epochs: int,
    seed_base: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    fixed_arch: Dict,
    patience: int,
    val_ratio: float,
    max_subjects: Optional[int],
    train_shuffle: bool,
):
    records_by_session = list_session_records(base_dir, sessions, max_subjects)
    num_class = DATASET_REGISTRY[dataset_name]["num_class"]
    test_metrics_all, val_metrics_all, histories, split_records = [], [], [], []

    for split_i, target_session in enumerate(sessions):
        source_sessions = [s for s in sessions if s != target_session]
        source_records = [r for s in source_sessions for r in records_by_session[str(s)]]
        target_records = records_by_session[str(target_session)]
        train_records, val_records = split_source_records(
            source_records,
            val_ratio=val_ratio,
            seed=seed_base + split_i + 10000,
        )
        x_tr, y_tr = load_original_records(train_records, dataset_name, seq_len, stride, fixed_arch["transpose"])
        x_val, y_val = load_original_records(val_records, dataset_name, seq_len, stride, fixed_arch["transpose"])
        if x_tr is None or x_val is None:
            continue

        tr_loader = original_legacy.make_loader(x_tr, y_tr, batch_size=batch_size, shuffle=train_shuffle)
        val_loader = original_legacy.make_loader(x_val, y_val, batch_size=batch_size, shuffle=False)

        first_te, first_y = load_original_records([target_records[0]], dataset_name, seq_len, stride, fixed_arch["transpose"])
        first_loader = original_legacy.make_loader(first_te, first_y, batch_size=batch_size, shuffle=False)
        set_all_seeds(seed_base + split_i * 100)
        model = original_legacy.build_model(
            num_chan=x_tr.shape[2],
            num_feat=x_tr.shape[3],
            num_class=num_class,
            fixed_arch=fixed_arch,
        )
        print(
            f"\n[Original {dataset_name} CS-{target_session}] "
            f"train_sessions={source_sessions} target_subjects={len(target_records)}"
        )
        _, val_metrics, history = train_original_fold(
            tr_loader,
            val_loader,
            first_loader,
            model=model,
            num_class=num_class,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
        )
        histories.append({
            "target_session": str(target_session),
            "train_sessions": source_sessions,
            "history": history,
        })

        for fold_i, test_record in enumerate(target_records):
            x_te, y_te = load_original_records([test_record], dataset_name, seq_len, stride, fixed_arch["transpose"])
            if x_te is None:
                continue
            te_loader = original_legacy.make_loader(x_te, y_te, batch_size=batch_size, shuffle=False)
            test_metrics = evaluate_original(te_loader, model, num_class=num_class)
            test_metrics_all.append(test_metrics)
            val_metrics_all.append(val_metrics)
            split_records.append({
                "target_session": str(target_session),
                "train_sessions": source_sessions,
                "fold": fold_i,
                "test_subject": test_record.name,
                "train_files": [f"{r.session}/{r.name}" for r in train_records],
                "val_files": [f"{r.session}/{r.name}" for r in val_records],
                "test_metrics": test_metrics,
                "best_val_acc": float(val_metrics["acc"]),
            })
            print(
                f"[Original {dataset_name} CS-{target_session} fold={fold_i:02d}] "
                f"test_subject={test_record.name} val_acc={val_metrics['acc']:.4f} test_acc={test_metrics['acc']:.4f} "
                f"test_bal_acc={test_metrics['bal_acc']:.4f} "
                f"test_macro_f1={test_metrics['macro_f1']:.4f} test_auroc={test_metrics['auroc']:.4f}"
            )

    return build_result_summaries(test_metrics_all, val_metrics_all), test_metrics_all, val_metrics_all, histories, split_records


def run_memory_cross_session(
    dataset_name: str,
    base_dir: str,
    sessions: Sequence[str],
    seq_len: int,
    stride: int,
    epochs: int,
    seed_base: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    fixed_arch: Dict,
    model_cfg: Dict,
    patience: int,
    val_ratio: float,
    max_subjects: Optional[int],
    train_shuffle: bool,
    memory_impl: str,
):
    records_by_session = list_session_records(base_dir, sessions, max_subjects)
    num_class = DATASET_REGISTRY[dataset_name]["num_class"]
    test_metrics_all, val_metrics_all, split_records = [], [], []

    for split_i, target_session in enumerate(sessions):
        source_sessions = [s for s in sessions if s != target_session]
        source_records = [r for s in source_sessions for r in records_by_session[str(s)]]
        target_records = records_by_session[str(target_session)]
        train_records, val_records = split_source_records(
            source_records,
            val_ratio=val_ratio,
            seed=seed_base + split_i + 10000,
        )
        x_tr, y_tr, sid_tr = load_memory_records(train_records, dataset_name, seq_len, stride, fixed_arch["transpose"])
        x_val, y_val, sid_val = load_memory_records(val_records, dataset_name, seq_len, stride, fixed_arch["transpose"])
        if x_tr is None or x_val is None:
            continue

        tr_loader = memory_legacy.make_loader(
            x_tr, y_tr, sid_tr, batch_size=batch_size, shuffle=train_shuffle, augment=False
        )
        val_loader = memory_legacy.make_loader(
            x_val, y_val, sid_val, batch_size=batch_size, shuffle=False, augment=False
        )

        first_te, first_y, first_sid = load_memory_records(
            [target_records[0]], dataset_name, seq_len, stride, fixed_arch["transpose"]
        )
        first_loader = memory_legacy.make_loader(
            first_te, first_y, first_sid, batch_size=batch_size, shuffle=False, augment=False
        )
        set_all_seeds(seed_base + split_i * 100)
        model = memory_legacy.build_model(
            num_chan=x_tr.shape[2],
            num_feat=x_tr.shape[3],
            num_class=num_class,
            fixed_arch=fixed_arch,
            model_cfg=model_cfg,
            memory_impl=memory_impl,
        )
        print(
            f"\n[Memory {dataset_name} CS-{target_session}] "
            f"train_sessions={source_sessions} target_subjects={len(target_records)}"
        )
        _, val_metrics = memory_legacy.train_one_fold(
            tr_loader,
            val_loader,
            first_loader,
            model=model,
            num_class=num_class,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            memory_impl=memory_impl,
        )

        for fold_i, test_record in enumerate(target_records):
            x_te, y_te, sid_te = load_memory_records([test_record], dataset_name, seq_len, stride, fixed_arch["transpose"])
            if x_te is None:
                continue
            te_loader = memory_legacy.make_loader(
                x_te, y_te, sid_te, batch_size=batch_size, shuffle=False, augment=False
            )
            test_metrics = memory_legacy.evaluate(te_loader, model, num_class=num_class)
            test_metrics_all.append(test_metrics)
            val_metrics_all.append(val_metrics)
            split_records.append({
                "target_session": str(target_session),
                "train_sessions": source_sessions,
                "fold": fold_i,
                "test_subject": test_record.name,
                "train_files": [f"{r.session}/{r.name}" for r in train_records],
                "val_files": [f"{r.session}/{r.name}" for r in val_records],
                "test_metrics": test_metrics,
                "best_val_acc": float(val_metrics["acc"]),
            })
            print(
                f"[Memory {dataset_name} CS-{target_session} fold={fold_i:02d}] "
                f"test_subject={test_record.name} val_acc={val_metrics['acc']:.4f} test_acc={test_metrics['acc']:.4f} "
                f"test_bal_acc={test_metrics['bal_acc']:.4f} "
                f"test_macro_f1={test_metrics['macro_f1']:.4f} test_auroc={test_metrics['auroc']:.4f}"
            )

    return build_result_summaries(test_metrics_all, val_metrics_all), test_metrics_all, val_metrics_all, split_records


def build_result_summaries(test_metrics_all: List[Dict], val_metrics_all: List[Dict]):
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
    return test_summary, val_summary


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print("Saved:", path)


def run_original_job(args) -> None:
    set_all_devices(args.cuda_device)
    set_all_seeds(args.seed_base)
    fixed_arch = fixed_arch_cfg()
    sessions = args.sessions or DATASET_REGISTRY[args.dataset]["sessions"]
    summaries, fold_metrics, val_metrics, histories, splits = run_original_cross_session(
        dataset_name=args.dataset,
        base_dir=args.base_dir,
        sessions=sessions,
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
        train_shuffle=args.train_shuffle,
    )
    test_summary, val_summary = summaries
    write_json(Path(args.save_name), {
        "dataset": args.dataset,
        "model": "Original_EmT",
        "fixed_arch": fixed_arch,
        "protocol": protocol_payload(args, memory_impl=None),
        "sessions": {str(s): {} for s in sessions},
        "cross_session": {
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": fold_metrics,
            "fold_val_metrics": val_metrics,
            "fold_histories": histories,
            "fold_splits": splits,
        },
    })
    print_summary("Original EmT", test_summary)


def run_memory_job(args) -> None:
    set_all_devices(args.cuda_device)
    set_all_seeds(args.seed_base)
    fixed_arch = fixed_arch_cfg()
    sessions = args.sessions or DATASET_REGISTRY[args.dataset]["sessions"]
    model_cfg = {
        "mem_size": args.mem_size,
        "mem_lam": args.mem_lam,
        "mem_write_tau": args.mem_write_tau,
        "read_sim_tau": args.read_sim_tau,
        "importance_mode": args.importance_mode,
        "mem_topk": parse_topk(args.mem_topk),
        "mem_temperature": args.mem_temperature,
        "mem_p_ratio": args.mem_p_ratio,
        "imp_alpha": args.imp_alpha,
        "write_max_per_step": args.write_max_per_step,
    }
    summaries, fold_metrics, val_metrics, splits = run_memory_cross_session(
        dataset_name=args.dataset,
        base_dir=args.base_dir,
        sessions=sessions,
        seq_len=args.seq_len,
        stride=args.stride,
        epochs=args.epochs,
        seed_base=args.seed_base,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        fixed_arch=fixed_arch,
        model_cfg=model_cfg,
        patience=args.patience,
        val_ratio=args.val_ratio,
        max_subjects=args.max_subjects,
        train_shuffle=args.train_shuffle,
        memory_impl=args.memory_impl,
    )
    test_summary, val_summary = summaries
    write_json(Path(args.save_name), {
        "dataset": args.dataset,
        "model": "OnlineMemory_fixed_old_config",
        "memory_impl": args.memory_impl,
        "fixed_arch": fixed_arch,
        "model_cfg": model_cfg,
        "protocol": protocol_payload(args, memory_impl=args.memory_impl),
        "sessions": {str(s): {} for s in sessions},
        "cross_session": {
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": fold_metrics,
            "fold_val_metrics": val_metrics,
            "fold_splits": splits,
        },
    })
    print_summary("OnlineMemory", test_summary)


def print_summary(method: str, test_summary: Dict) -> None:
    print(
        f"[{method} Cross-session] "
        f"test_acc={test_summary['acc']['mean']:.4f}±{test_summary['acc']['std']:.4f} "
        f"test_bal_acc={test_summary['bal_acc']['mean']:.4f}±{test_summary['bal_acc']['std']:.4f} "
        f"test_macro_f1={test_summary['macro_f1']['mean']:.4f}±{test_summary['macro_f1']['std']:.4f} "
        f"test_auroc={test_summary['auroc']['mean']:.4f}±{test_summary['auroc']['std']:.4f}"
    )


def protocol_payload(args, memory_impl: Optional[str]) -> Dict:
    payload = {
        "split": "cross_session_leave_one_session_out",
        "normalization": "subjectwise_zscore_before_sequence_legacy",
        "model_selection": "best_source_session_val_acc",
        "test_usage": "target_session_report_only_after_val_selection",
        "train_shuffle": bool(args.train_shuffle),
        "primary_metric": "acc",
        "reported_metrics": ["acc", "balanced_accuracy", "macro_f1", "macro_ovr_auroc"],
    }
    if memory_impl is not None:
        payload["memory_impl"] = memory_impl
    return payload


def fixed_arch_cfg() -> Dict:
    return dict(K=2, num_head=8, dim_head=16, hidden_graph=32, dropout=0.25,
                encoder_type="Cheby", transpose=True)


def parse_topk(value):
    if value is None or str(value).lower() in {"none", "null", "-1"}:
        return None
    return int(value)


def run_subprocess_job(job: Job, dry_run: bool = False) -> None:
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    command_text = " ".join(job.cmd)
    print("\n" + "=" * 100)
    print(f"[{job.name}]")
    print(command_text)
    print("log:", job.log_path)
    print("=" * 100)
    if dry_run:
        return
    with job.log_path.open("w", encoding="utf-8") as log:
        log.write(command_text + "\n\n")
        log.flush()
        proc = subprocess.Popen(job.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"[{job.name}] {line}", end="")
            log.write(line)
        ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, job.cmd)


def build_jobs(args) -> List[Job]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = 1 if args.smoke else args.epochs
    max_subjects = 4 if args.smoke else args.max_subjects
    sessions = ["1", "2", "3"]

    common = [
        "--dataset", "SEED",
        "--base_dir", args.base_dir,
        "--sessions", *sessions,
        "--seq_len", str(args.seq_len),
        "--stride", str(args.stride),
        "--epochs", str(epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--seed_base", str(args.seed_base),
        "--patience", str(args.patience),
        "--val_ratio", str(args.val_ratio),
        "--cuda_device", str(args.cuda_device),
    ]
    if max_subjects is not None:
        common.extend(["--max_subjects", str(max_subjects)])

    original_json = out_dir / "seed_cross_session_original_emt.json"
    original_cmd = [
        *python_script_cmd(args.python_exe, "run_seed_cross_session_fixed32.py"),
        "--mode", "original",
        *common,
        "--train_shuffle",
        "--save_name", str(original_json),
    ]

    memory_json = out_dir / "seed_cross_session_memory_old_m32_noshuffle.json"
    memory_cmd = [
        *python_script_cmd(args.python_exe, "run_seed_cross_session_fixed32.py"),
        "--mode", "memory",
        *common,
        "--no_train_shuffle",
        "--memory_impl", "old",
        "--mem_size", "32",
        "--mem_lam", "0.4",
        "--mem_write_tau", "0.2",
        "--read_sim_tau", "0.2",
        "--importance_mode", "delta",
        "--mem_topk", "none",
        "--mem_temperature", "1.0",
        "--mem_p_ratio", "0.25",
        "--imp_alpha", "1.0",
        "--write_max_per_step", "1",
        "--save_name", str(memory_json),
    ]
    return [
        Job("SEED Cross-session Original EmT", original_cmd, original_json.with_suffix(".log")),
        Job("SEED Cross-session OnlineMemory old m32 no-shuffle", memory_cmd, memory_json.with_suffix(".log")),
    ]


def parse_args():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_python = sys.executable

    parser = argparse.ArgumentParser(description="Run SEED cross-session Original EmT vs fixed-32 old OnlineMemory.")
    parser.add_argument("--mode", choices=["controller", "original", "memory"], default="controller")
    parser.add_argument("--out_dir", default=f"runs/seed_cross_session_fixed32_{stamp}")
    parser.add_argument("--python_exe", default=default_python)
    parser.add_argument("--dataset", default="SEED", choices=list(DATASET_REGISTRY.keys()))
    parser.add_argument("--base_dir", default="data/SEED/DE")
    parser.add_argument("--sessions", nargs="*", default=None)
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
    parser.add_argument("--cuda_device", type=int, default=3)
    parser.add_argument("--save_name", default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false")
    parser.set_defaults(train_shuffle=True)

    parser.add_argument("--memory_impl", default="old", choices=["old", "current"])
    parser.add_argument("--mem_size", type=int, default=32)
    parser.add_argument("--mem_lam", type=float, default=0.4)
    parser.add_argument("--mem_write_tau", type=float, default=0.2)
    parser.add_argument("--read_sim_tau", type=float, default=0.2)
    parser.add_argument("--importance_mode", default="delta", choices=["delta", "energy"])
    parser.add_argument("--mem_topk", default="none")
    parser.add_argument("--mem_temperature", type=float, default=1.0)
    parser.add_argument("--mem_p_ratio", type=float, default=0.25)
    parser.add_argument("--imp_alpha", type=float, default=1.0)
    parser.add_argument("--write_max_per_step", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "original":
        if args.save_name is None:
            raise ValueError("--save_name is required in original mode")
        run_original_job(args)
        return
    if args.mode == "memory":
        if args.save_name is None:
            raise ValueError("--save_name is required in memory mode")
        run_memory_job(args)
        return

    jobs = build_jobs(args)
    print("Output directory:", args.out_dir)
    print("CUDA device:", args.cuda_device)
    print("Mode:", "smoke" if args.smoke else "full")
    print("Dry run:", args.dry_run)
    for idx, job in enumerate(jobs, start=1):
        print(f"  {idx}. {job.name}")
    for job in jobs:
        run_subprocess_job(job, dry_run=args.dry_run)
    print("\nAll SEED cross-session jobs finished.")
    print("Results:", args.out_dir)


if __name__ == "__main__":
    main()
