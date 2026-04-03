"""Occupancy evaluation metrics matching OccAny paper Sec 4."""

from __future__ import annotations

import torch
from torch import Tensor


def compute_geometry_iou(pred: Tensor, gt: Tensor) -> dict[str, float]:
    """Compute binary IoU, precision, and recall for geometry-only evaluation.

    Args:
        pred: 3D voxel grid (float with threshold 0.5, or int/bool).
        gt: 3D voxel grid (int/bool), same shape as pred.

    Returns:
        Dict with keys ``iou``, ``precision``, ``recall``.
    """
    pred_bin = (pred > 0.5) if pred.is_floating_point() else pred.bool()
    gt_bin = gt.bool()

    pred_bin = pred_bin.view(-1)
    gt_bin = gt_bin.view(-1)

    tp = (pred_bin & gt_bin).sum().float()
    fp = (pred_bin & ~gt_bin).sum().float()
    fn = (~pred_bin & gt_bin).sum().float()

    iou = _safe_divide(tp, tp + fp + fn)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)

    return {
        "iou": iou.item(),
        "precision": precision.item(),
        "recall": recall.item(),
    }


def compute_semantic_iou(
    pred: Tensor,
    gt: Tensor,
    num_classes: int,
) -> dict[str, float | list[float]]:
    """Compute per-class IoU, mIoU, and mIoU-sc (scene completion, excluding class 0).

    Args:
        pred: 3D voxel grid of class indices ``[X, Y, Z]``.
        gt: 3D voxel grid of class indices ``[X, Y, Z]``, same shape.
        num_classes: Total number of semantic classes (including class 0 = free/empty).

    Returns:
        Dict with ``per_class_iou`` (list), ``miou``, ``miousc``.
    """
    pred_flat = pred.view(-1).long()
    gt_flat = gt.view(-1).long()

    per_class_iou: list[float] = []
    valid_ious: list[float] = []
    valid_ious_sc: list[float] = []  # excluding class 0

    for cls in range(num_classes):
        pred_mask = pred_flat == cls
        gt_mask = gt_flat == cls

        tp = (pred_mask & gt_mask).sum().float()
        fp = (pred_mask & ~gt_mask).sum().float()
        fn = (~pred_mask & gt_mask).sum().float()

        union = tp + fp + fn
        if union.item() == 0.0:
            # Class not present in pred or gt — skip for mean computation.
            per_class_iou.append(float("nan"))
            continue

        cls_iou = _safe_divide(tp, union).item()
        per_class_iou.append(cls_iou)
        valid_ious.append(cls_iou)
        if cls != 0:
            valid_ious_sc.append(cls_iou)

    miou = _mean_or_zero(valid_ious)
    miousc = _mean_or_zero(valid_ious_sc)

    return {
        "per_class_iou": per_class_iou,
        "miou": miou,
        "miousc": miousc,
    }


def compute_all_metrics(
    pred: Tensor,
    gt: Tensor,
    num_classes: int,
) -> dict[str, float | list[float]]:
    """Convenience: compute both geometry and semantic metrics.

    Args:
        pred: 3D voxel grid of class indices (0 = free/empty).
        gt: 3D voxel grid of class indices, same shape.
        num_classes: Number of semantic classes including class 0.

    Returns:
        Merged dict of geometry and semantic metrics. Geometry uses binary
        occupied/free distinction (class > 0 = occupied).
    """
    # Geometry: binary occupancy (any class > 0 is occupied).
    pred_binary = (pred > 0).float()
    gt_binary = (gt > 0).float()
    geo = compute_geometry_iou(pred_binary, gt_binary)

    sem = compute_semantic_iou(pred, gt, num_classes)

    return {**geo, **sem}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """Return 0 when denominator is 0 to avoid NaN."""
    if denominator.item() == 0.0:
        return torch.tensor(0.0, device=numerator.device)
    return numerator / denominator


def _mean_or_zero(values: list[float]) -> float:
    """Return the mean of *values*, or 0.0 if the list is empty."""
    if not values:
        return 0.0
    return sum(values) / len(values)
