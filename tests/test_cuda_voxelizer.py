"""Tests for CUDA-optimized voxelizer."""

from __future__ import annotations

import pytest
import torch

from anima_vis_occany.cuda.voxelizer_cuda import trilinear_voxelize_cuda, trilinear_voxelize_fused
from anima_vis_occany.data.layout import SEMANTIC_KITTI_GRID
from anima_vis_occany.inference.voxelizer import voxelize_trilinear
from anima_vis_occany.types import VoxelGridSpec

SMALL_GRID = VoxelGridSpec(
    shape=(16, 16, 8),
    voxel_size_m=1.0,
    origin_m=(0.0, 0.0, 0.0),
    semantic_classes=(),
)


def test_cuda_voxelizer_output_shape():
    pts = torch.randn(100, 3) * 5.0
    result = trilinear_voxelize_cuda(pts, SMALL_GRID)
    assert result.shape == (16, 16, 8)


def test_cuda_voxelizer_output_range():
    pts = torch.randn(500, 3) * 5.0
    result = trilinear_voxelize_cuda(pts, SMALL_GRID)
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_cuda_voxelizer_empty_points():
    pts = torch.empty(0, 3)
    result = trilinear_voxelize_cuda(pts, SMALL_GRID)
    assert result.shape == (16, 16, 8)
    assert result.sum() == 0.0


def test_cuda_voxelizer_points_outside_grid():
    pts = torch.tensor([[100.0, 100.0, 100.0], [-100.0, -100.0, -100.0]])
    result = trilinear_voxelize_cuda(pts, SMALL_GRID)
    assert result.sum() == 0.0


def test_cuda_vs_python_consistency():
    torch.manual_seed(42)
    pts = torch.randn(1000, 3) * 5.0
    cuda_result = trilinear_voxelize_cuda(pts, SMALL_GRID)
    python_result = voxelize_trilinear(pts, SMALL_GRID)
    assert torch.allclose(cuda_result, python_result, atol=1e-5), (
        f"Max diff: {(cuda_result - python_result).abs().max()}"
    )


def test_cuda_voxelizer_with_confidence():
    pts = torch.randn(200, 3) * 5.0
    conf = torch.rand(200)
    result = trilinear_voxelize_cuda(pts, SMALL_GRID, confidence=conf)
    assert result.shape == (16, 16, 8)
    assert result.min() >= 0.0


def test_fused_voxelizer_output_shape():
    recon = torch.randn(3, 8, 12, 3) * 5.0
    render = torch.randn(5, 4, 6, 3) * 5.0
    result = trilinear_voxelize_fused(recon, render, SMALL_GRID)
    assert result.shape == (16, 16, 8)


def test_fused_voxelizer_with_confidence():
    recon = torch.randn(3, 8, 12, 3) * 5.0
    render = torch.randn(5, 4, 6, 3) * 5.0
    recon_conf = torch.rand(3, 8, 12)
    render_conf = torch.rand(5, 4, 6)
    result = trilinear_voxelize_fused(
        recon,
        render,
        SMALL_GRID,
        recon_confidence=recon_conf,
        render_confidence=render_conf,
    )
    assert result.shape == (16, 16, 8)


def test_cuda_voxelizer_semantic_kitti_grid():
    pts = torch.randn(5000, 3) * 10.0
    result = trilinear_voxelize_cuda(pts, SEMANTIC_KITTI_GRID)
    assert result.shape == (256, 256, 32)


def test_invalid_points_shape():
    with pytest.raises(ValueError, match="points must be"):
        trilinear_voxelize_cuda(torch.randn(10, 4), SMALL_GRID)
