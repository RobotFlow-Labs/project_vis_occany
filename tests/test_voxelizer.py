import torch

from anima_vis_occany.inference.voxelizer import voxelize_trilinear
from anima_vis_occany.types import VoxelGridSpec


def test_voxelizer_returns_expected_grid_shape() -> None:
    grid = VoxelGridSpec(
        shape=(8, 8, 4),
        voxel_size_m=1.0,
        origin_m=(0.0, 0.0, 0.0),
        semantic_classes=("empty", "occupied"),
    )
    points = torch.tensor([[1.2, 2.4, 0.5], [3.1, 3.1, 1.1]])

    occupancy = voxelize_trilinear(points, grid)

    assert occupancy.shape == (8, 8, 4)
    assert occupancy.sum() > 0
