"""Tests for SemanticKITTI and Occ3D-nuScenes benchmark adapters."""

from __future__ import annotations

import torch

from anima_vis_occany.eval.occ3d_nuscenes import Occ3DNuScenesBenchmark
from anima_vis_occany.eval.semantic_kitti import SemanticKITTIBenchmark

# --- SemanticKITTI ---


def test_semantic_kitti_benchmark_spec():
    bench = SemanticKITTIBenchmark()
    spec = bench.benchmark
    assert spec.voxel_grid.shape == (256, 256, 32)
    assert spec.voxel_grid.voxel_size_m == 0.2
    assert spec.name == "semantic_kitti"
    assert "sequence" in spec.supported_modes
    assert "monocular" in spec.supported_modes


def test_semantic_kitti_class_names():
    names = SemanticKITTIBenchmark.class_names()
    assert isinstance(names, tuple)
    assert len(names) == 19
    assert "car" in names


def test_semantic_kitti_load_gt_missing_file():
    gt = SemanticKITTIBenchmark.load_ground_truth(
        sequence_id=99, frame_id=999999, data_root="/nonexistent/path"
    )
    assert gt.shape == (256, 256, 32)
    assert gt.dtype == torch.long
    assert gt.sum().item() == 0


def test_semantic_kitti_evaluate_sample():
    bench = SemanticKITTIBenchmark()
    pred = torch.randint(0, 20, (256, 256, 32))
    gt = torch.randint(0, 20, (256, 256, 32))
    metrics = bench.evaluate_sample(pred_occupancy=pred, gt_tensor=gt)
    assert "iou" in metrics
    assert "miou" in metrics
    assert "miousc" in metrics
    assert 0.0 <= metrics["iou"] <= 1.0
    assert 0.0 <= metrics["miou"] <= 1.0


# --- Occ3D-nuScenes ---


def test_occ3d_nuscenes_benchmark_spec():
    bench = Occ3DNuScenesBenchmark()
    spec = bench.benchmark
    assert spec.voxel_grid.shape == (200, 200, 16)
    assert spec.voxel_grid.voxel_size_m == 0.4
    assert spec.name == "occ3d_nuscenes"
    assert "surround" in spec.supported_modes
    assert "sequence" in spec.supported_modes


def test_occ3d_nuscenes_class_names():
    names = Occ3DNuScenesBenchmark.class_names()
    assert isinstance(names, tuple)
    assert len(names) == 16
    assert "car" in names


def test_occ3d_nuscenes_load_gt_missing_file():
    gt = Occ3DNuScenesBenchmark.load_ground_truth(
        scene_token="fake_scene",
        sample_token="fake_sample",
        data_root="/nonexistent/path",
    )
    assert gt.shape == (200, 200, 16)
    assert gt.dtype == torch.long
    assert gt.sum().item() == 0


def test_occ3d_nuscenes_evaluate_sample():
    bench = Occ3DNuScenesBenchmark()
    pred = torch.randint(0, 17, (200, 200, 16))
    gt = torch.randint(0, 17, (200, 200, 16))
    metrics = bench.evaluate_sample(pred_occupancy=pred, gt_tensor=gt)
    assert "iou" in metrics
    assert "miou" in metrics
    assert "miousc" in metrics
    assert 0.0 <= metrics["iou"] <= 1.0
    assert 0.0 <= metrics["miou"] <= 1.0
