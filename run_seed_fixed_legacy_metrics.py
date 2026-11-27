import argparse
import json

import seed_online_memory_legacy_protocol as legacy_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run fixed old OnlineMemory config on SEED-family datasets with ACC/BalAcc/F1/AUROC."
    )
    parser.add_argument("--dataset", required=True, choices=list(legacy_metrics.DATASET_REGISTRY.keys()))
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--sessions", nargs="*", default=None)
    parser.add_argument("--save_name", required=True)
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
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--cuda_device", type=int, default=0)
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true")
    parser.add_argument("--no_train_shuffle", dest="train_shuffle", action="store_false")
    parser.set_defaults(train_shuffle=True)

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


def parse_topk(value):
    if value is None or str(value).lower() in {"none", "null", "-1"}:
        return None
    return int(value)


def main():
    args = parse_args()
    legacy_metrics.set_runtime_device(args.cuda_device)
    legacy_metrics.set_seed(args.seed_base)

    sessions = args.sessions
    if sessions is None:
        sessions = legacy_metrics.DATASET_REGISTRY[args.dataset]["sessions"]

    fixed_arch = dict(
        K=2,
        num_head=8,
        dim_head=16,
        hidden_graph=32,
        dropout=0.25,
        encoder_type="Cheby",
        transpose=True,
    )
    model_cfg = dict(
        mem_size=args.mem_size,
        mem_lam=args.mem_lam,
        mem_write_tau=args.mem_write_tau,
        read_sim_tau=args.read_sim_tau,
        importance_mode=args.importance_mode,
        mem_topk=parse_topk(args.mem_topk),
        mem_temperature=args.mem_temperature,
        mem_p_ratio=args.mem_p_ratio,
        imp_alpha=args.imp_alpha,
        write_max_per_step=args.write_max_per_step,
    )

    results = {
        "dataset": args.dataset,
        "model": "OnlineMemory_fixed_old_config",
        "memory_impl": "old",
        "fixed_arch": fixed_arch,
        "model_cfg": model_cfg,
        "protocol": {
            "split": "subject_level_LOSO",
            "normalization": "subjectwise_zscore_before_sequence_legacy",
            "model_selection": "best_val_acc",
            "hyperparameter_search": "disabled_fixed_legacy_config",
            "train_shuffle": bool(args.train_shuffle),
            "reported_metrics": ["acc", "balanced_accuracy", "macro_f1", "macro_ovr_auroc"],
        },
        "sessions": {},
    }

    for session in sessions:
        print(
            f"\n\n#################### {args.dataset} Session {session} "
            f"| fixed legacy OnlineMemory metrics ####################"
        )
        test_summary, val_summary, fold_metrics, val_metrics = legacy_metrics.run_loso_session(
            dataset_name=args.dataset,
            session=session,
            base_dir=args.base_dir,
            seq_len=args.seq_len,
            stride=args.stride,
            epochs=args.epochs,
            augment=args.augment,
            seed_base=args.seed_base,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            fixed_arch=fixed_arch,
            model_cfg=model_cfg,
            patience=args.patience,
            val_ratio=args.val_ratio,
            max_subjects=args.max_subjects,
            transpose=fixed_arch["transpose"],
            verbose=True,
            train_shuffle=args.train_shuffle,
            memory_impl="old",
        )
        results["sessions"][str(session)] = {
            "test_metrics": test_summary,
            "val_metrics": val_summary,
            "fold_test_metrics": fold_metrics,
            "fold_val_metrics": val_metrics,
        }
        print(
            f"[Session {session}] "
            f"test_acc={test_summary['acc']['mean']:.4f}±{test_summary['acc']['std']:.4f} "
            f"test_bal_acc={test_summary['bal_acc']['mean']:.4f}±{test_summary['bal_acc']['std']:.4f} "
            f"test_macro_f1={test_summary['macro_f1']['mean']:.4f}±{test_summary['macro_f1']['std']:.4f} "
            f"test_auroc={test_summary['auroc']['mean']:.4f}±{test_summary['auroc']['std']:.4f}"
        )

    with open(args.save_name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved:", args.save_name)


if __name__ == "__main__":
    main()
