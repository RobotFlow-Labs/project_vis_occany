"""Tests for cached KITTI dataset loader."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from anima_vis_occany.data.cached_dataset import (
    CachedKITTIDataset,
    CachedKITTISequenceDataset,
)


@pytest.fixture
def mock_cache(tmp_path):
    """Create minimal mock cache files for testing."""
    voxel_dir = tmp_path / "voxels"
    dinov2_dir = tmp_path / "dinov2"
    pc_dir = tmp_path / "pointclouds"
    for d in (voxel_dir, dinov2_dir, pc_dir):
        d.mkdir()

    for i in range(10):
        fname = f"{i:06d}.pt"
        torch.save(torch.randn(2, 256, 256, 32), voxel_dir / fname)
        torch.save(torch.randn(512, 384), dinov2_dir / fname)
        torch.save(torch.randn(8192, 3).half(), pc_dir / fname)

    return voxel_dir, dinov2_dir, pc_dir


def test_dataset_length(mock_cache):
    voxel_dir, dinov2_dir, pc_dir = mock_cache
    ds = CachedKITTIDataset(
        voxel_cache_dir=str(voxel_dir),
        dinov2_cache_dir=str(dinov2_dir),
        pointcloud_cache_dir=str(pc_dir),
        split="train",
    )
    assert len(ds) == 9  # 90% of 10


def test_dataset_item_shapes(mock_cache):
    voxel_dir, dinov2_dir, pc_dir = mock_cache
    ds = CachedKITTIDataset(
        voxel_cache_dir=str(voxel_dir),
        dinov2_cache_dir=str(dinov2_dir),
        pointcloud_cache_dir=str(pc_dir),
        split="train",
    )
    sample = ds[0]
    assert sample["voxel_occupancy"].shape == (256, 256, 32)
    assert sample["voxel_semantics"].shape == (256, 256, 32)
    assert sample["dinov2_features"].shape == (512, 384)
    assert sample["point_cloud"].shape == (8192, 3)
    assert isinstance(sample["frame_id"], int)


def test_dataset_dtypes(mock_cache):
    voxel_dir, dinov2_dir, pc_dir = mock_cache
    ds = CachedKITTIDataset(
        voxel_cache_dir=str(voxel_dir),
        dinov2_cache_dir=str(dinov2_dir),
        pointcloud_cache_dir=str(pc_dir),
    )
    sample = ds[0]
    assert sample["voxel_occupancy"].dtype == torch.float32
    assert sample["voxel_semantics"].dtype == torch.int64
    assert sample["dinov2_features"].dtype == torch.float32
    assert sample["point_cloud"].dtype == torch.float32


def test_sequence_dataset(mock_cache):
    voxel_dir, dinov2_dir, pc_dir = mock_cache
    ds = CachedKITTISequenceDataset(
        sequence_length=3,
        voxel_cache_dir=str(voxel_dir),
        dinov2_cache_dir=str(dinov2_dir),
        pointcloud_cache_dir=str(pc_dir),
        split="train",
    )
    assert len(ds) > 0
    sample = ds[0]
    assert sample["voxel_occupancy"].shape[0] == 3
    assert sample["point_clouds"].shape[0] == 3
    assert len(sample["frame_ids"]) == 3


def test_empty_cache():
    with tempfile.TemporaryDirectory() as tmp:
        voxel_dir = Path(tmp) / "v"
        dinov2_dir = Path(tmp) / "d"
        pc_dir = Path(tmp) / "p"
        for d in (voxel_dir, dinov2_dir, pc_dir):
            d.mkdir()
        ds = CachedKITTIDataset(
            voxel_cache_dir=str(voxel_dir),
            dinov2_cache_dir=str(dinov2_dir),
            pointcloud_cache_dir=str(pc_dir),
        )
        assert len(ds) == 0
