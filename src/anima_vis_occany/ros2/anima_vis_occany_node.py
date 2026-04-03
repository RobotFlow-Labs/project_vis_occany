"""ROS2 node for VIS-OCCANY 3-D occupancy prediction.

All ``rclpy`` imports are guarded so the module can be imported and
contract-tested in environments where ROS2 is not installed.
"""

from __future__ import annotations

import time
from typing import Any

try:
    from rclpy.node import Node

    HAS_RCLPY = True
except ImportError:
    HAS_RCLPY = False

    class _StubLogger:
        """Minimal logger used when rclpy is absent."""

        def info(self, msg: str) -> None:
            print(f"[INFO] {msg}")

        def warn(self, msg: str) -> None:
            print(f"[WARN] {msg}")

        def error(self, msg: str) -> None:
            print(f"[ERROR] {msg}")

    class _StubPublisher:
        """No-op publisher."""

        def publish(self, msg: Any) -> None:  # noqa: ARG002
            pass

    class _StubParam:
        """Parameter stub that returns an empty string."""

        @property
        def value(self) -> str:
            return ""

    class Node:  # type: ignore[no-redef]
        """Lightweight stand-in so the node class can be instantiated
        without a running ROS2 runtime."""

        def __init__(self, name: str) -> None:
            self._name = name

        def get_logger(self) -> _StubLogger:
            return _StubLogger()

        def create_subscription(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
            pass

        def create_publisher(self, *args: Any, **kwargs: Any) -> _StubPublisher:  # noqa: ARG002
            return _StubPublisher()

        def create_timer(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
            pass

        def declare_parameter(self, *args: Any, **kwargs: Any) -> _StubParam:  # noqa: ARG002
            return _StubParam()


import numpy as np

from anima_vis_occany.ros2.messages import (
    frames_from_ros_images,
    occupancy_to_ros_msg,
    semantic_masks_to_ros_msg,
)


class VisOccAnyNode(Node):
    """ROS2 node that wraps the OccAny inference pipeline.

    Parameters declared on the node:

    * ``mode`` -- inference mode (``"sequence"`` | ``"monocular"`` |
      ``"surround"``).  Default ``"sequence"``.
    * ``checkpoint_id`` -- optional checkpoint identifier.
    * ``topic_prefix`` -- prefix for published topics.  Default
      ``"/vis_occany"``.
    * ``semantic_prompts`` -- comma-separated list of semantic class names
      to query (empty string = no semantic segmentation).
    """

    def __init__(self, name: str = "vis_occany_node") -> None:
        super().__init__(name)

        # -- Declare parameters ------------------------------------------------
        self._mode_param = self.declare_parameter("mode", "sequence")
        self._checkpoint_param = self.declare_parameter("checkpoint_id", "")
        self._prefix_param = self.declare_parameter("topic_prefix", "/vis_occany")
        self._prompts_param = self.declare_parameter("semantic_prompts", "")

        # -- Pipeline (lazily initialised via setup_inference) -----------------
        self._pipeline: Any | None = None
        self._ready: bool = False
        self._start_time: float = time.time()

        # -- Publishers --------------------------------------------------------
        prefix = self._prefix_param.value or "/vis_occany"
        self._occ_pub = self.create_publisher(dict, f"{prefix}/occupancy", 10)
        self._sem_pub = self.create_publisher(dict, f"{prefix}/semantic", 10)

        self.get_logger().info(
            f"VisOccAnyNode created  mode={self._mode_param.value}  prefix={prefix}"
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup_inference(self) -> None:
        """Load the OccAny inference pipeline.

        This is separated from ``__init__`` so callers can control *when*
        the (potentially heavy) model weights are loaded.
        """
        from anima_vis_occany.inference.pipeline import OccAnyInferencePipeline

        self.get_logger().info("Loading OccAny inference pipeline ...")
        self._pipeline = OccAnyInferencePipeline.from_settings()
        self._ready = True
        self.get_logger().info("Pipeline ready.")

    # ------------------------------------------------------------------
    # Inference entry point
    # ------------------------------------------------------------------

    def on_image_bundle(self, images: list[np.ndarray]) -> dict[str, Any]:
        """Run inference on a bundle of images and publish results.

        Parameters
        ----------
        images:
            List of ``(H, W, 3)`` uint8 numpy arrays.

        Returns
        -------
        dict
            ``{"occupancy": <dict>, "semantic": <dict>}`` — the published
            messages as plain dicts (useful for testing / logging).
        """
        if self._pipeline is None:
            self.get_logger().error("Pipeline not initialised — call setup_inference() first.")
            return {}

        mode_str = self._mode_param.value or "sequence"
        checkpoint_id = self._checkpoint_param.value or None

        prompts_raw = self._prompts_param.value or ""
        semantic_prompts: list[str] = (
            [p.strip() for p in prompts_raw.split(",") if p.strip()] if prompts_raw else []
        )

        # Convert images ---------------------------------------------------
        tensor, mode = frames_from_ros_images(images, mode=mode_str)

        # Run pipeline -----------------------------------------------------
        output = self._pipeline.run(
            frames=tensor,
            mode=mode,
            semantic_prompts=semantic_prompts,
            checkpoint_id=checkpoint_id,
        )

        # Publish occupancy ------------------------------------------------
        occ_msg = occupancy_to_ros_msg(output.occupancy, frame_id="map")
        self._occ_pub.publish(occ_msg)

        # Publish semantic masks -------------------------------------------
        sem_msg = semantic_masks_to_ros_msg(output.semantic_masks, frame_id="map")
        self._sem_pub.publish(sem_msg)

        self.get_logger().info(
            f"Published occupancy {list(output.occupancy.shape)}  "
            f"semantic labels={list(output.semantic_masks.keys())}"
        )

        return {"occupancy": occ_msg, "semantic": sem_msg}

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        """Return a health / status dict for the node."""
        return {
            "node": self._name if hasattr(self, "_name") else "vis_occany_node",
            "ready": self._ready,
            "pipeline_loaded": self._pipeline is not None,
            "mode": self._mode_param.value,
            "uptime_s": round(time.time() - self._start_time, 1),
        }
