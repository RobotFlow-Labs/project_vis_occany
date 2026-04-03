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
