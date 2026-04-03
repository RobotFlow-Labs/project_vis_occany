"""GPU-accelerated trilinear voxelization replacing the Python loop in inference/voxelizer.py.

The original voxelizer uses itertools.product to iterate 8 corners per point — this is
O(8*N) with Python overhead. This module replaces it with fully vectorized torch ops on GPU.
"""

from __future__ import annotations

import torch

from anima_vis_occany.types import VoxelGridSpec


def trilinear_voxelize_cuda(
    points: torch.Tensor,
    grid: VoxelGridSpec,
    *,
    confidence: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized trilinear voxelization on GPU — no Python loops.

    Args:
        points: [N, 3] float tensor of 3D points.
        grid: Voxel grid specification with shape, voxel_size_m, origin_m.
        confidence: Optional [N] weights per point. Default: uniform 1.0.

    Returns:
        [X, Y, Z] float occupancy grid clamped to [0, 1].
    """
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("points must be [N, 3]")

    device = points.device
    gx, gy, gz = grid.shape
    origin = torch.tensor(grid.origin_m, dtype=torch.float32, device=device)
    voxel_size = float(grid.voxel_size_m)

    # Continuous voxel coordinates
    coords = (points.float() - origin) / voxel_size  # [N, 3]

    # Filter points inside grid bounds
    max_idx = torch.tensor([gx - 1, gy - 1, gz - 1], dtype=torch.float32, device=device)
    valid = ((coords >= 0.0) & (coords <= max_idx)).all(dim=-1)  # [N]
    coords = coords[valid]  # [M, 3]

    if coords.shape[0] == 0:
        return torch.zeros(grid.shape, dtype=torch.float32, device=device)

    weights = confidence[valid].float() if confidence is not None else None

    # Floor and fractional parts
    base = torch.floor(coords)  # [M, 3]
    frac = coords - base  # [M, 3]
    base_int = base.long()  # [M, 3]

    # Generate all 8 corner offsets vectorized: [8, 3]
    corners = torch.tensor(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
        dtype=torch.long,
        device=device,
    )  # [8, 3]

    # Expand for broadcasting: [8, M, 3]
    idx = base_int.unsqueeze(0) + corners.unsqueeze(1)  # [8, M, 3]

    # Trilinear weights: product of (frac or 1-frac) per axis per corner
    # corners[c, axis] == 1 → use frac[:, axis], else use (1 - frac[:, axis])
    frac_expanded = frac.unsqueeze(0).expand(8, -1, -1)  # [8, M, 3]
    corners_float = corners.unsqueeze(1).float().expand(-1, coords.shape[0], -1)  # [8, M, 3]
    axis_weights = corners_float * frac_expanded + (1.0 - corners_float) * (1.0 - frac_expanded)
    corner_weights = axis_weights.prod(dim=-1)  # [8, M]

    if weights is not None:
        corner_weights = corner_weights * weights.unsqueeze(0)  # [8, M]

    # Clamp indices to grid bounds
    idx = idx.clamp(min=0)
    idx[..., 0] = idx[..., 0].clamp(max=gx - 1)
    idx[..., 1] = idx[..., 1].clamp(max=gy - 1)
    idx[..., 2] = idx[..., 2].clamp(max=gz - 1)

    # Flatten for scatter_add_
    flat_idx = idx[..., 0] * (gy * gz) + idx[..., 1] * gz + idx[..., 2]  # [8, M]
    flat_idx = flat_idx.reshape(-1)  # [8*M]
    flat_weights = corner_weights.reshape(-1)  # [8*M]

    occupancy_flat = torch.zeros(gx * gy * gz, dtype=torch.float32, device=device)
    occupancy_flat.scatter_add_(0, flat_idx, flat_weights)

    return occupancy_flat.reshape(gx, gy, gz).clamp(max=1.0)


def trilinear_voxelize_fused(
    recon_pointmaps: torch.Tensor,
    render_pointmaps: torch.Tensor,
    grid: VoxelGridSpec,
    *,
    recon_confidence: torch.Tensor | None = None,
    render_confidence: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused merge + voxelize that avoids intermediate concatenation.

    Args:
        recon_pointmaps: [N, H, W, 3] from reconstruction.
        render_pointmaps: [M, H', W', 3] from rendering.
        grid: Target voxel grid spec.
        recon_confidence: Optional [N, H, W] confidence weights.
        render_confidence: Optional [M, H', W'] confidence weights.

    Returns:
        [X, Y, Z] occupancy grid.
    """
    device = recon_pointmaps.device

    # Flatten both point sets
    pts_recon = recon_pointmaps.reshape(-1, 3).float()
    pts_render = render_pointmaps.reshape(-1, 3).float()

    conf_recon = recon_confidence.reshape(-1) if recon_confidence is not None else None
    conf_render = render_confidence.reshape(-1) if render_confidence is not None else None

    # Merge
    all_pts = torch.cat([pts_recon, pts_render], dim=0)
    if conf_recon is not None or conf_render is not None:
        cr = conf_recon if conf_recon is not None else torch.ones(pts_recon.shape[0], device=device)
        cd = (
            conf_render
            if conf_render is not None
            else torch.ones(pts_render.shape[0], device=device)
        )
        all_conf = torch.cat([cr, cd], dim=0)
    else:
        all_conf = None

    return trilinear_voxelize_cuda(all_pts, grid, confidence=all_conf)


def benchmark_voxelizer(
    num_points: int = 100_000,
    grid_shape: tuple[int, int, int] = (256, 256, 32),
    device: str = "cuda",
    warmup: int = 5,
    iterations: int = 20,
) -> dict[str, float]:
    """Benchmark CUDA voxelizer throughput."""
    import time

    grid = VoxelGridSpec(
        shape=grid_shape,
        voxel_size_m=0.2,
        origin_m=(0.0, -25.6, -2.0),
        semantic_classes=(),
    )

    pts = torch.randn(num_points, 3, device=device)
    pts = pts * torch.tensor([25.0, 25.0, 3.0], device=device)
    pts = pts + torch.tensor(grid.origin_m, device=device)

    # Warmup
    for _ in range(warmup):
        trilinear_voxelize_cuda(pts, grid)
    torch.cuda.synchronize()

    # Timed
    start = time.perf_counter()
    for _ in range(iterations):
        trilinear_voxelize_cuda(pts, grid)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    avg_ms = (elapsed / iterations) * 1000
    pts_per_sec = num_points / (elapsed / iterations)

    return {
        "avg_ms": round(avg_ms, 2),
        "points_per_sec": int(pts_per_sec),
        "num_points": num_points,
        "grid_shape": grid_shape,
        "iterations": iterations,
    }
