"""Contract tests for the ROS2 integration layer.

These tests verify message conversion and node instantiation **without**
requiring a ROS2 installation.  When ``rclpy`` is absent the node falls
back to lightweight stubs so all assertions still hold.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from anima_vis_occany.ros2.anima_vis_occany_node import VisOccAnyNode
from anima_vis_occany.ros2.messages import (
    frames_from_ros_images,
    occupancy_to_ros_msg,
    semantic_masks_to_ros_msg,
)

# ---------------------------------------------------------------------------
# frames_from_ros_images
# ---------------------------------------------------------------------------


class TestFramesFromRosImages:
    def test_shape(self) -> None:
        """3 images of (480, 640, 3) produce tensor [3, 480, 640, 3]."""
        imgs = [np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(3)]
        tensor, mode = frames_from_ros_images(imgs, mode="sequence")
        assert tensor.shape == (3, 480, 640, 3)
        assert mode == "sequence"

    def test_normalization(self) -> None:
        """Output values are float32 in [0, 1]."""
        imgs = [np.full((2, 2, 3), 255, dtype=np.uint8)]
        tensor, _ = frames_from_ros_images(imgs, mode="monocular")
        assert tensor.dtype == torch.float32
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0
        assert torch.allclose(tensor, torch.ones_like(tensor))

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            frames_from_ros_images([], mode="sequence")

    def test_invalid_mode_raises(self) -> None:
        imgs = [np.zeros((4, 4, 3), dtype=np.uint8)]
        with pytest.raises(ValueError, match="mode"):
            frames_from_ros_images(imgs, mode="invalid")


# ---------------------------------------------------------------------------
# occupancy_to_ros_msg
# ---------------------------------------------------------------------------


class TestOccupancyToRosMsg:
    def test_structure(self) -> None:
        """Returned dict has header, shape, data, encoding."""
        occ = torch.rand(16, 16, 16)
        msg = occupancy_to_ros_msg(occ, frame_id="map")
        assert "header" in msg
        assert "shape" in msg
        assert "data" in msg
        assert "encoding" in msg

    def test_header_fields(self) -> None:
        occ = torch.rand(4, 4, 4)
        msg = occupancy_to_ros_msg(occ, frame_id="base_link")
        assert msg["header"]["frame_id"] == "base_link"
        assert "sec" in msg["header"]["stamp"]
        assert "nanosec" in msg["header"]["stamp"]

    def test_shape_matches(self) -> None:
        occ = torch.rand(8, 10, 12)
        msg = occupancy_to_ros_msg(occ)
        assert msg["shape"] == [8, 10, 12]
        assert len(msg["data"]) == 8 * 10 * 12

    def test_encoding(self) -> None:
        occ = torch.rand(2, 2, 2)
        msg = occupancy_to_ros_msg(occ)
        assert msg["encoding"] == "float32"

    def test_non_3d_raises(self) -> None:
        with pytest.raises(ValueError, match="3-D"):
            occupancy_to_ros_msg(torch.rand(4, 4))


# ---------------------------------------------------------------------------
# semantic_masks_to_ros_msg
# ---------------------------------------------------------------------------


class TestSemanticMasksToRosMsg:
    def test_structure(self) -> None:
        """Returned dict has header, labels, masks."""
        masks = {
            "car": torch.rand(64, 64),
            "pedestrian": torch.rand(64, 64),
        }
        msg = semantic_masks_to_ros_msg(masks, frame_id="map")
        assert "header" in msg
        assert "labels" in msg
        assert "masks" in msg

    def test_labels_match(self) -> None:
        masks = {"road": torch.rand(8, 8), "sky": torch.rand(8, 8)}
        msg = semantic_masks_to_ros_msg(masks)
        assert msg["labels"] == ["road", "sky"]
        assert len(msg["masks"]) == 2

    def test_mask_entries(self) -> None:
        masks = {"wall": torch.rand(3, 5)}
        msg = semantic_masks_to_ros_msg(masks)
        entry = msg["masks"][0]
        assert "shape" in entry
        assert "data" in entry
        assert entry["shape"] == [3, 5]
        assert len(entry["data"]) == 15

    def test_empty_masks(self) -> None:
        msg = semantic_masks_to_ros_msg({})
        assert msg["labels"] == []
        assert msg["masks"] == []


# ---------------------------------------------------------------------------
# VisOccAnyNode
# ---------------------------------------------------------------------------


class TestVisOccAnyNode:
    def test_instantiation(self) -> None:
        """Node can be created without error (uses stub if no rclpy)."""
        node = VisOccAnyNode("test")
        assert node is not None

    def test_has_required_methods(self) -> None:
        """Node exposes on_image_bundle, setup_inference, get_status."""
        node = VisOccAnyNode("test")
        assert callable(getattr(node, "on_image_bundle", None))
        assert callable(getattr(node, "setup_inference", None))
        assert callable(getattr(node, "get_status", None))

    def test_get_status_returns_dict(self) -> None:
        node = VisOccAnyNode("test")
        status = node.get_status()
        assert isinstance(status, dict)
        assert "ready" in status
        assert status["ready"] is False
        assert "pipeline_loaded" in status
