import torch

from anima_vis_occany.data.layout import (
    OCC3D_NUSCENES_BENCHMARK,
    OCC3D_NUSCENES_GRID,
    SEMANTIC_KITTI_BENCHMARK,
)
from anima_vis_occany.types import FrameBundle


def test_occ3d_grid_shape() -> None:
    assert OCC3D_NUSCENES_GRID.shape == (200, 200, 16)
    assert OCC3D_NUSCENES_BENCHMARK.sequence_length == 5


def test_frame_bundle_validation_sequence() -> None:
    bundle = FrameBundle(
        frames=torch.zeros((5, 160, 512, 3)),
        mode="sequence",
        frame_rate_hz=2,
    )
    bundle.validate()
    assert SEMANTIC_KITTI_BENCHMARK.supported_modes == ("sequence", "monocular")


def test_frame_bundle_validation_monocular_rejects_multiple_frames() -> None:
    bundle = FrameBundle(
        frames=torch.zeros((2, 160, 512, 3)),
        mode="monocular",
        frame_rate_hz=2,
    )
    try:
        bundle.validate()
    except ValueError as exc:
        assert "exactly one frame" in str(exc)
    else:
        raise AssertionError("expected monocular validation failure")
