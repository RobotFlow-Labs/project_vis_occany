"""Losses used by the reconstruction and rendering scaffolds."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812


def _broadcast_confidence(confidence: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    conf = confidence.float()
    while conf.ndim < reference.ndim:
        conf = conf.unsqueeze(-1)
    return conf


def _masked_reduce(
    loss_map: torch.Tensor, confidence: torch.Tensor | None, min_confidence: float
) -> torch.Tensor:
    if confidence is None:
        return loss_map.mean()
    weights = _broadcast_confidence(confidence, loss_map)
    mask = (weights >= min_confidence).float()
    masked_weights = weights * mask
    denom = masked_weights.sum()
    if float(denom.detach()) < 1e-8:
        return loss_map.new_zeros(())
    return (loss_map * masked_weights).sum() / denom


def global_pointmap_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor | None = None,
    min_confidence: float = 0.0,
) -> torch.Tensor:
    loss_map = F.l1_loss(prediction.float(), target.float(), reduction="none")
    return _masked_reduce(loss_map, confidence, min_confidence=min_confidence)


def local_pointmap_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor | None = None,
    min_confidence: float = 0.0,
) -> torch.Tensor:
    loss_map = F.smooth_l1_loss(prediction.float(), target.float(), reduction="none")
    return _masked_reduce(loss_map, confidence, min_confidence=min_confidence)


def segmentation_forcing_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor,
    min_confidence: float = 0.5,
) -> torch.Tensor:
    loss_map = F.mse_loss(prediction.float(), target.float(), reduction="none")
    return _masked_reduce(loss_map, confidence, min_confidence=min_confidence)


def encoder_distillation_loss(
    student_features: list[torch.Tensor] | tuple[torch.Tensor, ...],
    teacher_features: list[torch.Tensor] | tuple[torch.Tensor, ...],
    confidence: torch.Tensor | None = None,
    min_confidence: float = 0.0,
) -> torch.Tensor:
    if len(student_features) != len(teacher_features):
        raise ValueError(
            "student_features and teacher_features must have the same number of levels"
        )

    total = None
    for student, teacher in zip(student_features, teacher_features, strict=True):
        student_tensor = student.float()
        teacher_tensor = teacher.float()
        if teacher_tensor.shape[-2:] != student_tensor.shape[-2:]:
            teacher_tensor = F.interpolate(
                teacher_tensor,
                size=student_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        loss_map = F.mse_loss(student_tensor, teacher_tensor, reduction="none")
        level_loss = _masked_reduce(loss_map, confidence, min_confidence=min_confidence)
        total = level_loss if total is None else total + level_loss

    if total is None:
        return torch.zeros(())
    return total


def voxel_occupancy_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    pos_weight: float = 10.0,
) -> torch.Tensor:
    """Binary cross-entropy loss for voxel occupancy with class imbalance handling.

    Only ~0.5% of voxels are occupied, so pos_weight upweights occupied cells.

    Args:
        pred: [X, Y, Z] predicted occupancy (0-1 from CUDA voxelizer).
        gt: [X, Y, Z] ground-truth binary occupancy.
        pos_weight: Weight for positive (occupied) voxels.
    """
    pred_flat = pred.float().reshape(-1).clamp(1e-7, 1 - 1e-7)
    gt_flat = (gt > 0).float().reshape(-1)
    pw = torch.tensor(pos_weight, device=pred.device)
    return F.binary_cross_entropy_with_logits(
        torch.logit(pred_flat), gt_flat, pos_weight=pw
    )


def project_pointcloud_to_grid(
    point_clouds: torch.Tensor,
    spatial_size: tuple[int, int],
    x_range: tuple[float, float] = (-25.6, 25.6),
    y_range: tuple[float, float] = (-25.6, 25.6),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bin 3D point clouds into a 2D spatial grid for pointmap targets.

    Args:
        point_clouds: [B, N, 3] xyz points.
        spatial_size: (H, W) output grid size.
        x_range: (min, max) x-axis range for binning.
        y_range: (min, max) y-axis range for binning.

    Returns:
        target_grid: [B, H, W, 3] averaged point positions per cell.
        valid_mask: [B, H, W] boolean mask where cells have points.
    """
    batch, num_pts, _ = point_clouds.shape
    h, w = spatial_size
    device = point_clouds.device

    target = torch.zeros(batch, h, w, 3, device=device)
    counts = torch.zeros(batch, h, w, device=device)

    x = point_clouds[..., 0]
    y = point_clouds[..., 1]

    xi = ((x - x_range[0]) / (x_range[1] - x_range[0]) * (w - 1)).long().clamp(0, w - 1)
    yi = ((y - y_range[0]) / (y_range[1] - y_range[0]) * (h - 1)).long().clamp(0, h - 1)

    flat_idx = yi * w + xi  # [B, N]

    for b in range(batch):
        idx = flat_idx[b]  # [N]
        pts = point_clouds[b]  # [N, 3]
        target_flat = target[b].reshape(-1, 3)  # [H*W, 3]
        target_flat.scatter_add_(0, idx.unsqueeze(-1).expand(-1, 3), pts)
        counts[b].reshape(-1).scatter_add_(
            0, idx, torch.ones(num_pts, device=device)
        )

    valid = counts > 0
    target = target / counts.clamp(min=1).unsqueeze(-1)

    return target, valid
