"""Occ3D-nuScenes benchmark adapter for OccAny evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from anima_vis_occany.data.layout import (
    OCC3D_NUSCENES_BENCHMARK,
    OCC3D_NUSCENES_CLASSES,
)
from anima_vis_occany.eval.metrics import compute_all_metrics
from anima_vis_occany.types import BenchmarkSpec

logger = logging.getLogger(__name__)


class Occ3DNuScenesBenchmark:
    """Evaluation adapter for the Occ3D-nuScenes occupancy benchmark."""

    # Grid constants from the benchmark spec.
    _GRID_SHAPE = OCC3D_NUSCENES_BENCHMARK.voxel_grid.shape  # (200, 200, 16)
    _NUM_CLASSES = len(OCC3D_NUSCENES_CLASSES) + 1  # +1 for class 0 (free)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def benchmark(self) -> BenchmarkSpec:
        """Return the canonical :class:`BenchmarkSpec` for Occ3D-nuScenes."""
        return OCC3D_NUSCENES_BENCHMARK

    # ------------------------------------------------------------------
    # Ground-truth loading
    # ------------------------------------------------------------------

    @staticmethod
    def load_ground_truth(
        scene_token: str,
        sample_token: str,
        data_root: str,
    ) -> Tensor:
        """Load a voxel ground-truth from the Occ3D-nuScenes layout.

        Expected path::

            {data_root}/gts/{scene_token}/{sample_token}/labels.npz

        The ``'semantics'`` key is loaded and reshaped to ``(200, 200, 16)``.
        If the file does not exist a zero tensor is returned.
        """
        gt_path = Path(data_root) / "gts" / scene_token / sample_token / "labels.npz"
        if not gt_path.is_file():
            logger.warning("GT file not found, returning zeros: %s", gt_path)
            return torch.zeros(OCC3D_NUSCENES_BENCHMARK.voxel_grid.shape, dtype=torch.long)

        data = np.load(str(gt_path))
        if "semantics" not in data:
            logger.warning("Key 'semantics' missing in %s, returning zeros", gt_path)
            return torch.zeros(OCC3D_NUSCENES_BENCHMARK.voxel_grid.shape, dtype=torch.long)

        semantics = data["semantics"]
        expected_numel = 200 * 200 * 16
        flat = semantics.flatten()
        if flat.size < expected_numel:
            logger.warning(
                "GT semantics too small (%d), padding with zeros: %s",
                flat.size,
                gt_path,
            )
            padded = np.zeros(expected_numel, dtype=flat.dtype)
            padded[: flat.size] = flat
            flat = padded
        else:
            flat = flat[:expected_numel]

        voxel_grid = flat.reshape(OCC3D_NUSCENES_BENCHMARK.voxel_grid.shape)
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

        Provide *either* ``gt_path`` (path to an ``labels.npz`` file) or
        ``gt_tensor`` directly.
        """
        if gt_tensor is None:
            if gt_path is None:
                raise ValueError("Provide gt_path or gt_tensor.")
            data = np.load(gt_path)
            semantics = data["semantics"]
            expected = 200 * 200 * 16
            flat = semantics.flatten()
            if flat.size < expected:
                padded = np.zeros(expected, dtype=flat.dtype)
                padded[: flat.size] = flat
                flat = padded
            else:
                flat = flat[:expected]
            gt_tensor = torch.from_numpy(flat.reshape(self._GRID_SHAPE).copy()).long()

        return compute_all_metrics(pred_occupancy, gt_tensor, self._NUM_CLASSES)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def class_names() -> tuple[str, ...]:
        """Return the semantic class names (excluding class 0 = free)."""
        return OCC3D_NUSCENES_CLASSES
