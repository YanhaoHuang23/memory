from __future__ import annotations

import numpy as np
import torch
from torch import nn


def make_cross_entropy_loss(train_loader, device, loss_weighting: str = "none") -> nn.Module:
    """Build CE loss, optionally using inverse-frequency class weights."""
    if loss_weighting == "none":
        return nn.CrossEntropyLoss().to(device)
    if loss_weighting != "balanced":
        raise ValueError(f"Unknown loss_weighting: {loss_weighting}")

    labels = getattr(train_loader.dataset, "labels", None)
    if labels is None:
        raise ValueError("Balanced CE requires train_loader.dataset.labels")

    labels = np.asarray(labels, dtype=np.int64)
    if labels.size == 0:
        return nn.CrossEntropyLoss().to(device)

    num_classes = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = labels.size / (num_classes * np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight_tensor).to(device)
