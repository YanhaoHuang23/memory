#!/usr/bin/env python3
"""Within-subject channel and band masking sensitivity for a frozen DREAMER model.

The analysis masks one normalized input band or channel at a time and reports
the change in cross-entropy on all windows from the held-out participant. It
is a perturbation sensitivity analysis, not a cortical source map or a causal
neurophysiological result.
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
import torch.nn.functional as F
from scipy.interpolate import griddata

import dreamer_online_loso as dlo
from dreamer_retrieval_case_study import architecture


ROOT = Path(__file__).resolve().parent
NAMES = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
POS = {"AF3":(-.38,.78), "AF4":(.38,.78), "F7":(-.83,.52), "F3":(-.38,.52),
       "F4":(.38,.52), "F8":(.83,.52), "FC5":(-.68,.30), "FC6":(.68,.30),
       "T7":(-.98,0), "T8":(.98,0), "P7":(-.82,-.52), "P8":(.82,-.52),
       "O1":(-.30,-.88), "O2":(.30,-.88)}
BANDS = ["Theta", "Alpha", "Beta", "Gamma"]


@torch.no_grad()
def loss(model, x, y, device):
    logits = model(torch.from_numpy(x).to(device), mem_update=False)
    return float(F.cross_entropy(logits, torch.from_numpy(y).long().to(device)).item())


def topomap(ax, values):
    pts = np.asarray([POS[n] for n in NAMES])
    xi, yi = np.mgrid[-1.05:1.05:180j, -1.05:1.05:180j]
    zi = griddata(pts, values, (xi, yi), method="cubic")
    nearest = griddata(pts, values, (xi, yi), method="nearest")
    zi[np.isnan(zi)] = nearest[np.isnan(zi)]
    zi[(xi * xi + yi * yi) > 1.02**2] = np.nan
    vmax = max(float(np.max(np.abs(values))), 1e-4)
    im = ax.imshow(zi.T, extent=(-1.05,1.05,-1.05,1.05), origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.add_patch(plt.Circle((0,0),1.02,fill=False,color="#34495E",lw=1.1)); ax.plot([-.11,0,.11],[.99,1.12,.99],color="#34495E",lw=1.1)
    ax.scatter(pts[:,0],pts[:,1],s=14,c="white",edgecolors="#34495E",lw=.4,zorder=3)
    ax.set(xticks=[], yticks=[], aspect="equal", title="Channel masking sensitivity")
    for spine in ax.spines.values(): spine.set_visible(False)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="runs/npj_interpretability_20260901/dreamer_case/subject14_memory_checkpoint.pt")
    p.add_argument("--data-dir", default="data/DREAMER/DREAMER_pre/valence")
    p.add_argument("--subject-id", type=int, default=14)
    p.add_argument("--output", default="runs/npj_interpretability_20260901/dreamer_masking")
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=20)
    p.add_argument("--stride", type=int, default=10)
    args = p.parse_args()
    output = ROOT / args.output; output.mkdir(parents=True, exist_ok=True)
    dlo.set_runtime_device(args.cuda_device)
    # The checkpoint is generated locally by dreamer_retrieval_case_study.py
    # and contains NumPy normalization arrays in addition to model tensors.
    state = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    x, y = dlo.preprocess_subject_npz(str(Path(args.data_dir) / f"subject_{args.subject_id:02d}.npz"), args.seq_len, args.stride)
    x = dlo.apply_normalization(x, state["mean"], state["std"])
    model = dlo.build_model(x.shape[2], x.shape[3], 2, architecture(), "current")
    model.load_state_dict(state["state_dict"]); model.eval()
    base = loss(model, x, y, dlo.device)
    channel = []
    for c in range(x.shape[2]):
        masked = x.copy(); masked[:, :, c, :] = 0.0
        channel.append(loss(model, masked, y, dlo.device) - base)
    band = []
    for b in range(x.shape[3]):
        masked = x.copy(); masked[:, :, :, b] = 0.0
        band.append(loss(model, masked, y, dlo.device) - base)
    result = {"protocol": "frozen subject-14 DREAMER valence checkpoint; one-at-a-time masking to normalized training mean; all held-out windows",
              "baseline_cross_entropy": base, "channel_delta_cross_entropy": dict(zip(NAMES, channel)),
              "band_delta_cross_entropy": dict(zip(BANDS, band))}
    (output / "dreamer_valence_masking_sensitivity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios":[1,1.1]})
    image = topomap(axes[0], np.asarray(channel))
    fig.colorbar(image, ax=axes[0], fraction=.046, pad=.04, label="$\\Delta$ cross-entropy")
    colors = ["#4C78A8", "#72B7B2", "#F2B134", "#E8752B"]
    axes[1].bar(np.arange(len(BANDS)), band, color=colors)
    axes[1].axhline(0, color="#607D8B", lw=.8)
    axes[1].set(xticks=np.arange(len(BANDS)), xticklabels=BANDS, ylabel="$\\Delta$ cross-entropy", title="Band masking sensitivity")
    axes[1].grid(axis="y", alpha=.22)
    fig.suptitle("Frozen-model input masking sensitivity: DREAMER valence subject 14", fontsize=11.5, weight="bold", y=.99)
    fig.text(.5,.01,"Positive values indicate higher held-out cross-entropy after masking. This is input sensitivity, not source localization or causal evidence.",
             ha="center", fontsize=7.0, color="#607D8B")
    fig.tight_layout(rect=(0,.06,1,.92))
    for ext in ("pdf", "png"):
        fig.savefig(output / f"dreamer_valence_masking_sensitivity.{ext}", dpi=350, bbox_inches="tight")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
