"""TTVA pose sampling used by the inference pipeline."""

from __future__ import annotations

import math

import torch

from anima_vis_occany.config import VisOccAnySettings, load_settings
from anima_vis_occany.types import InferenceMode


def _anchor_pose(poses: torch.Tensor) -> torch.Tensor:
    if poses.ndim != 2 or poses.shape[-1] != 7:
        raise ValueError("poses must be [N, 7]")
    return poses[-1]


def sample_ttva_views(
    poses: torch.Tensor,
    mode: InferenceMode,
    settings: VisOccAnySettings | None = None,
) -> torch.Tensor:
    cfg = settings or load_settings()
    anchor = _anchor_pose(poses).float()
    device = anchor.device

    if mode == "monocular":
        steps = cfg.inference.monocular_n_fwd
        shift = cfg.inference.monocular_forward_shift_m
        offsets = torch.linspace(0.0, shift, steps, device=device)
        translations = torch.stack(
            [offsets, torch.zeros_like(offsets), torch.zeros_like(offsets)], dim=-1
        )
    elif mode == "surround":
        angles = torch.tensor(
            cfg.inference.horizontal_angles_deg, dtype=torch.float32, device=device
        )
        radians = torch.deg2rad(angles)
        translations = torch.stack(
            [
                torch.cos(radians) * cfg.inference.lateral_shift_m,
                torch.sin(radians) * cfg.inference.lateral_shift_m,
                torch.zeros_like(radians),
            ],
            dim=-1,
        )
    else:
        steps = cfg.inference.sequence_n_fwd
        shift = cfg.inference.sequence_forward_shift_m
        offsets = torch.linspace(0.0, shift, steps, device=device)
        y_offsets = torch.sin(torch.linspace(0.0, math.pi, steps, device=device)) * 0.1
        translations = torch.stack([offsets, y_offsets, torch.zeros_like(offsets)], dim=-1)

    sampled = anchor.unsqueeze(0).repeat(translations.shape[0], 1)
    sampled[:, :3] = sampled[:, :3] + translations
    return sampled
