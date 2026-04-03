"""Tokenize sampled poses into rendering-stage conditioning tokens."""

from __future__ import annotations

import math

import torch


def tokenize_novel_views(
    poses: torch.Tensor,
    spatial_size: tuple[int, int],
    feature_dim: int,
) -> torch.Tensor:
    if poses.ndim != 2 or poses.shape[-1] != 7:
        raise ValueError("poses must be [N, 7]")

    height, width = spatial_size
    token_count = height * width
    ys = torch.linspace(-1.0, 1.0, height, device=poses.device)
    xs = torch.linspace(-1.0, 1.0, width, device=poses.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1).reshape(1, token_count, 2)
    repeated_grid = grid.expand(poses.shape[0], -1, -1)
    repeated_pose = poses.unsqueeze(1).expand(-1, token_count, -1)
    base = torch.cat([repeated_pose, repeated_grid], dim=-1)
    if base.shape[-1] < feature_dim:
        repeats = math.ceil(feature_dim / base.shape[-1])
        base = base.repeat(1, 1, repeats)
    return base[..., :feature_dim]
