"""Tests for anima_vis_occany.eval.metrics."""

from __future__ import annotations

import math

import pytest
import torch

from anima_vis_occany.eval.metrics import (
    compute_all_metrics,
    compute_geometry_iou,
    compute_semantic_iou,
)


def test_geometry_iou_identical_grids():
    grid = torch.ones(8, 8, 4)
    result = compute_geometry_iou(grid, grid)
    assert result["iou"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)


def test_geometry_iou_disjoint_grids():
    pred = torch.zeros(8, 8, 4)
    gt = torch.ones(8, 8, 4)
    result = compute_geometry_iou(pred, gt)
    assert result["iou"] == pytest.approx(0.0)
    assert result["precision"] == pytest.approx(0.0)
    assert result["recall"] == pytest.approx(0.0)


def test_geometry_iou_partial_overlap():
    pred = torch.zeros(4, 4, 4)
    gt = torch.zeros(4, 4, 4)
    # pred occupies first 2 along dim-0, gt occupies first 3 along dim-0
    pred[:2] = 1.0
    gt[:3] = 1.0
    result = compute_geometry_iou(pred, gt)
    # TP = 2*4*4=32, FP = 0, FN = 1*4*4=16 => IoU = 32/(32+0+16) = 2/3
    assert result["iou"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert result["precision"] == pytest.approx(1.0, abs=1e-6)
    assert result["recall"] == pytest.approx(2.0 / 3.0, abs=1e-6)


def test_semantic_iou_perfect():
    grid = torch.randint(0, 5, (8, 8, 4))
    result = compute_semantic_iou(grid, grid, num_classes=5)
    # All present classes should have IoU = 1.0
    for cls_iou in result["per_class_iou"]:
        if not math.isnan(cls_iou):
            assert cls_iou == pytest.approx(1.0)
    assert result["miou"] == pytest.approx(1.0)


def test_semantic_iou_empty_class():
    grid = torch.ones(4, 4, 4, dtype=torch.long) * 2  # only class 2
    result = compute_semantic_iou(grid, grid, num_classes=5)
    # Classes 0, 1, 3, 4 are absent -> NaN
    assert math.isnan(result["per_class_iou"][0])
    assert math.isnan(result["per_class_iou"][1])
    assert result["per_class_iou"][2] == pytest.approx(1.0)
    assert math.isnan(result["per_class_iou"][3])
    assert math.isnan(result["per_class_iou"][4])


def test_miousc_excludes_free_space():
    # Class 0 present everywhere in pred but class 1 in gt => class 0 IoU is low.
    pred = torch.zeros(4, 4, 4, dtype=torch.long)  # all class 0
    gt = torch.zeros(4, 4, 4, dtype=torch.long)
    gt[:2] = 1  # half is class 1
    result = compute_semantic_iou(pred, gt, num_classes=2)
    # Class 0: TP=32, FP=0, FN=0 => wait, pred is all 0, gt[:2]=1.
    # Class 0: pred_mask=all, gt_mask=gt[2:] (32 voxels). TP=32, FP=32, FN=0 => 32/64=0.5
    # Class 1: pred_mask=none, gt_mask=gt[:2] (32). TP=0, FP=0, FN=32 => 0/32=0.0
    # mIoU = (0.5 + 0.0) / 2 = 0.25
    # mIoU_sc (excluding class 0) = 0.0 / 1 = 0.0
    assert result["miou"] == pytest.approx(0.25, abs=1e-6)
    assert result["miousc"] == pytest.approx(0.0, abs=1e-6)


def test_compute_all_metrics_returns_both():
    grid = torch.randint(0, 3, (4, 4, 4))
    result = compute_all_metrics(grid, grid, num_classes=3)
    assert "iou" in result
    assert "miou" in result
    assert "miousc" in result
    assert "precision" in result
    assert "per_class_iou" in result
