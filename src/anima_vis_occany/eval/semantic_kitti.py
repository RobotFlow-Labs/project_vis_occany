"""SemanticKITTI benchmark adapter for OccAny evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from anima_vis_occany.data.layout import (
    SEMANTIC_KITTI_BENCHMARK,
    SEMANTIC_KITTI_CLASSES,
)
from anima_vis_occany.eval.metrics import compute_all_metrics
from anima_vis_occany.types import BenchmarkSpec

logger = logging.getLogger(__name__)


class SemanticKITTIBenchmark:
    """Evaluation adapter for the SemanticKITTI occupancy benchmark."""

    # Grid constants from the benchmark spec.
    _GRID_SHAPE = SEMANTIC_KITTI_BENCHMARK.voxel_grid.shape  # (256, 256, 32)
    _NUM_CLASSES = len(SEMANTIC_KITTI_CLASSES) + 1  # +1 for class 0 (free)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def benchmark(self) -> BenchmarkSpec:
        """Return the canonical :class:`BenchmarkSpec` for SemanticKITTI."""
        return SEMANTIC_KITTI_BENCHMARK

    # ------------------------------------------------------------------
    # Ground-truth loading
    # ------------------------------------------------------------------

    @staticmethod
    def load_ground_truth(
        sequence_id: int,
        frame_id: int,
        data_root: str,
    ) -> Tensor:
        """Load a voxel ground-truth label from the SemanticKITTI layout.

        Expected path::

            {data_root}/sequences/{seq:02d}/voxels/{frame:06d}.bin

        The binary file is read as ``uint8`` and reshaped to ``(256, 256, 32)``.
        If the file does not exist a zero tensor of the same shape is returned.
        """
        gt_path = (
            Path(data_root) / "sequences" / f"{sequence_id:02d}" / "voxels" / f"{frame_id:06d}.bin"
        )
        if not gt_path.is_file():
            logger.warning("GT file not found, returning zeros: %s", gt_path)
            return torch.zeros(SEMANTIC_KITTI_BENCHMARK.voxel_grid.shape, dtype=torch.long)

        raw = np.fromfile(str(gt_path), dtype=np.uint8)
        expected_numel = 256 * 256 * 32
        if raw.size < expected_numel:
            logger.warning(
                "GT file too small (%d bytes), padding with zeros: %s",
                raw.size,
                gt_path,
            )
            padded = np.zeros(expected_numel, dtype=np.uint8)
            padded[: raw.size] = raw
            raw = padded
        else:
            raw = raw[:expected_numel]

        voxel_grid = raw.reshape(SEMANTIC_KITTI_BENCHMARK.voxel_grid.shape)
        return torch.from_numpy(voxel_grid.copy()).long()

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_sample(
        self,
        pred_occupancy: Tensor,
        gt_path: str | None = None,
        gt_tensor: Tensor | None = None,
    ) -> dict[str, float | list[float]]:
        """Compute all metrics for a single prediction / GT pair.

        Provide *either* ``gt_path`` (path to a ``.bin`` file to load) or
        ``gt_tensor`` directly.
        """
        if gt_tensor is None:
            if gt_path is None:
                raise ValueError("Provide gt_path or gt_tensor.")
            raw = np.fromfile(gt_path, dtype=np.uint8)
            expected = 256 * 256 * 32
            if raw.size < expected:
                padded = np.zeros(expected, dtype=np.uint8)
                padded[: raw.size] = raw
                raw = padded
            else:
                raw = raw[:expected]
            gt_tensor = torch.from_numpy(raw.reshape(self._GRID_SHAPE).copy()).long()

        return compute_all_metrics(pred_occupancy, gt_tensor, self._NUM_CLASSES)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def class_names() -> tuple[str, ...]:
        """Return the semantic class names (excluding class 0 = free)."""
        return SEMANTIC_KITTI_CLASSES
