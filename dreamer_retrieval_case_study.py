#!/usr/bin/env python3
"""Trace one prespecified, held-out DREAMER valence retrieval case.

The target participant defaults to subject 14 because its held-out accuracy is
the median of the 23 folds in the already reported DREAMER valence result. The
window is selected before inspecting its retrieved labels: among correctly
classified windows, it is the one whose prediction confidence is closest to
the participant-specific median. The output is therefore illustrative rather
than a quantitative estimate of retrieval quality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import dreamer_online_loso as dlo


ROOT = Path(__file__).resolve().parent
STATE_NAMES = {0: "low valence", 1: "high valence"}
COLORS = {0: "#3B75AF", 1: "#E8752B"}


def architecture() -> dict:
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


def make_case_figure(case: dict, output: Path) -> None:
    retrieved = case["retrieved_items"]
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    ax.set_xlim(0, 10); ax.set_ylim(-0.6, len(retrieved) + 1.6); ax.axis("off")
    target = case["target"]
    ax.text(.2, len(retrieved) + 1.25, "Illustrative frozen-memory retrieval case", fontsize=12,
            weight="bold", color="#203040")
    ax.text(.2, len(retrieved) + .88,
            "DREAMER valence; held-out subject selected by median fold accuracy; window selected by median correct confidence.",
            fontsize=7.3, color="#607D8B")
    ax.text(.2, len(retrieved) + .42,
            f"Query: subject {target['subject_id']:02d} | true {target['true_label']} | predicted {target['predicted_label']} | p(high) = {target['probability_high']:.3f}",
            fontsize=8.7, color="#203040", weight="bold")
    qcolor = COLORS[target["true_label_id"]]
    ax.scatter([.62], [len(retrieved) / 2], s=700, color=qcolor, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(.62, len(retrieved) / 2, "query", ha="center", va="center", fontsize=7.6, color="white", weight="bold")
    ax.text(1.22, len(retrieved) / 2 + .26, f"token {case['token_index'] + 1}", fontsize=8, color="#607D8B")
    ax.text(1.22, len(retrieved) / 2 - .15, f"max similarity {case['max_similarity']:.3f}", fontsize=8, color="#607D8B")
    for row, item in enumerate(retrieved):
        y = len(retrieved) - 1 - row
        ax.annotate("", xy=(3.1, y), xytext=(1.75, len(retrieved) / 2),
                    arrowprops=dict(arrowstyle="->", color="#B4C3CC", lw=1.0))
        color = COLORS.get(item["label_id"], "#999999")
        ax.scatter([3.45], [y], s=260, color=color, edgecolor="white", linewidth=1.0, zorder=3)
        ax.text(3.78, y + .14, f"rank {row + 1}: source subject {item['source_subject_id']:02d}",
                fontsize=8.4, color="#203040", va="center", weight="bold")
        ax.text(3.78, y - .18, f"{item['label']} | cosine similarity {item['similarity']:.3f}",
                fontsize=7.5, color="#607D8B", va="center")
    fig.tight_layout(pad=.5)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"dreamer_valence_retrieval_case.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prespecified DREAMER retrieval-case audit.")
    parser.add_argument("--data-dir", default="data/DREAMER/DREAMER_pre/valence")
    parser.add_argument("--subject-id", type=int, default=14)
    parser.add_argument("--output", default="runs/npj_interpretability_20260901/dreamer_case")
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed-base", type=int, default=20)
    parser.add_argument("--val-ratio", type=float, default=.2)
    args = parser.parse_args()

    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    dlo.set_runtime_device(args.cuda_device)
    data_dir = Path(args.data_dir)
    files = sorted(path.name for path in data_dir.glob("subject_*.npz"))
    test_name = f"subject_{args.subject_id:02d}.npz"
    if test_name not in files:
        raise ValueError(f"{test_name} not found in {data_dir}")
    fold = files.index(test_name)
    dlo.set_seed(args.seed_base + fold)
    train_files, val_files = dlo.split_train_val_by_subject_fixed(
        [name for name in files if name != test_name], args.val_ratio, 10_000 + fold
    )
    xtr, ytr, sidtr = dlo.collect_data_from_files(str(data_dir), train_files, args.seq_len, args.stride)
    xval, yval, sidval = dlo.collect_data_from_files(str(data_dir), val_files, args.seq_len, args.stride)
    xte, yte = dlo.preprocess_subject_npz(str(data_dir / test_name), args.seq_len, args.stride)
    mean, std = dlo.compute_normalization_stats(xtr)
    xtr, xval, xte = (dlo.apply_normalization(xtr, mean, std), dlo.apply_normalization(xval, mean, std),
                      dlo.apply_normalization(xte, mean, std))
    sidte = np.full(len(yte), args.subject_id, dtype=np.int64)
    model = dlo.build_model(xtr.shape[2], xtr.shape[3], 2, architecture(), "current")
    model, best_val_acc, _, _ = dlo.train_one_fold_online(
        dlo.make_loader(xtr, ytr, args.batch_size, True, sidtr),
        dlo.make_loader(xval, yval, args.batch_size, False, sidval), model,
        args.epochs, args.lr, args.weight_decay, args.patience, "current", "none",
    )
    memory_labels = model.memory.mem_y[:model.memory.mem_len_total].detach().cpu().numpy()
    memory_subjects = model.memory.mem_subject[:model.memory.mem_len_total].detach().cpu().numpy()
    loader = dlo.make_loader(xte, yte, args.batch_size, False, sidte)
    model.eval(); records = []
    with torch.no_grad():
        offset = 0
        for x, y, sid in loader:
            logits, info = model(x.to(dlo.device), mem_update=False, return_memory_info=True)
            prob = torch.softmax(logits, 1).cpu().numpy()
            top_idx = info["top_indices"].numpy()
            top_val = info["top_values"].numpy()
            max_sim = info["max_sim"].numpy()
            can_read = info["can_read"].numpy()
            for i in range(len(y)):
                records.append({"index": offset + i, "true": int(y[i]), "pred": int(prob[i].argmax()),
                                "p_high": float(prob[i, 1]), "confidence": float(prob[i].max()),
                                "top_indices": top_idx[i], "top_values": top_val[i],
                                "max_sim": max_sim[i], "can_read": can_read[i]})
            offset += len(y)
    correct = [r for r in records if r["true"] == r["pred"]]
    pool = correct if correct else records
    median_confidence = float(np.median([r["confidence"] for r in pool]))
    selected = min(pool, key=lambda r: abs(r["confidence"] - median_confidence))
    valid = np.flatnonzero(selected["can_read"])
    token = int(valid[np.argmax(selected["max_sim"][valid])]) if len(valid) else int(np.argmax(selected["max_sim"]))
    items = []
    for index, similarity in zip(selected["top_indices"][token], selected["top_values"][token]):
        index = int(index)
        if index < 0 or index >= len(memory_labels):
            continue
        label = int(memory_labels[index])
        items.append({"memory_slot": index, "label_id": label, "label": STATE_NAMES.get(label, str(label)),
                      "source_subject_id": int(memory_subjects[index]), "similarity": float(similarity)})
    case = {"selection": {"participant": "subject 14, median accuracy fold in the previously reported 23-fold valence result",
                           "window": "correctly classified window closest to the participant-specific median prediction confidence"},
            "protocol": {"train_memory_update": True, "test_memory_update": False, "bank_frozen_for_target": True,
                         "top_k": 8, "best_validation_accuracy": float(best_val_acc)},
            "target": {"subject_id": args.subject_id, "window_index": selected["index"], "true_label_id": selected["true"],
                       "true_label": STATE_NAMES[selected["true"]], "predicted_label": STATE_NAMES[selected["pred"]],
                       "probability_high": selected["p_high"], "confidence": selected["confidence"]},
            "token_index": token, "max_similarity": float(selected["max_sim"][token]), "retrieved_items": items,
            "memory_summary": model.memory.memory_summary()}
    (output / "dreamer_valence_retrieval_case.json").write_text(json.dumps(case, indent=2), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "test_subject": args.subject_id,
                "train_subjects": train_files, "val_subjects": val_files}, output / "subject14_memory_checkpoint.pt")
    make_case_figure(case, output)
    print(json.dumps(case, indent=2), flush=True)


if __name__ == "__main__":
    main()
