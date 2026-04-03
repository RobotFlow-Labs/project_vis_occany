"""Point aggregation and trilinear voxelization."""

from __future__ import annotations

import itertools

import torch

from anima_vis_occany.types import VoxelGridSpec


def merge_pointmaps(*pointmaps: torch.Tensor) -> torch.Tensor:
    flattened = []
    for pointmap in pointmaps:
        if pointmap.ndim != 4 or pointmap.shape[-1] != 3:
            raise ValueError("pointmaps must be [N, H, W, 3]")
        flattened.append(pointmap.reshape(-1, 3))
    return torch.cat(flattened, dim=0)


def voxelize_trilinear(points: torch.Tensor, grid: VoxelGridSpec) -> torch.Tensor:
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("points must be [N, 3]")

    occupancy = torch.zeros(grid.shape, dtype=torch.float32, device=points.device)
    origin = torch.tensor(grid.origin_m, dtype=points.dtype, device=points.device)
    coords = (points - origin) / float(grid.voxel_size_m)

    max_index = torch.tensor(grid.shape, dtype=points.dtype, device=points.device) - 1.0
    valid = ((coords >= 0.0) & (coords <= max_index)).all(dim=-1)
    coords = coords[valid]
    if coords.numel() == 0:
        return occupancy

    base = torch.floor(coords)
    frac = coords - base
    base_index = base.long()

    for corner in itertools.product((0, 1), repeat=3):
        offset = torch.tensor(corner, dtype=torch.long, device=points.device)
        idx = base_index + offset
        in_bounds = ((idx >= 0) & (idx < torch.tensor(grid.shape, device=points.device))).all(
            dim=-1
        )
        if not bool(in_bounds.any()):
            continue
        idx = idx[in_bounds]
        local_frac = frac[in_bounds]
        corner_weights = torch.ones(idx.shape[0], dtype=points.dtype, device=points.device)
        for axis, axis_offset in enumerate(corner):
            axis_frac = local_frac[:, axis]
            corner_weights = corner_weights * (axis_frac if axis_offset == 1 else (1.0 - axis_frac))
        occupancy.index_put_(
            (idx[:, 0], idx[:, 1], idx[:, 2]),
            corner_weights.float(),
            accumulate=True,
        )

    return occupancy.clamp(max=1.0)
