"""Tests for the production deployment utilities."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

from anima_vis_occany.production.health import HealthStatus, compute_health
from anima_vis_occany.production.manifest import DeploymentManifest, build_manifest


def test_build_manifest_returns_valid_model() -> None:
    manifest = build_manifest()
    assert isinstance(manifest, DeploymentManifest)
    assert manifest.module_name == "vis_occany"
    assert manifest.version  # non-empty
    assert len(manifest.benchmark_targets) > 0


def test_manifest_checkpoint_existence_check() -> None:
    manifest = build_manifest()
    assert len(manifest.checkpoints) >= 1
    for entry in manifest.checkpoints:
        assert isinstance(entry.exists, bool)


def test_health_report_structure() -> None:
    report = compute_health()
    assert report.module == "vis_occany"
    assert report.version  # non-empty
    assert report.backend  # non-empty
    assert isinstance(report.checks, dict)
    assert "checkpoint_available" in report.checks
    assert "backend_detected" in report.checks
    assert "semantic_assets_available" in report.checks
    assert isinstance(report.warnings, list)
    assert isinstance(report.status, HealthStatus)


def test_health_degraded_without_semantic_assets() -> None:
    """When semantic asset paths do not exist, status should be DEGRADED (not UNHEALTHY)."""
    from anima_vis_occany.config import load_settings

    settings = load_settings()
    # Point semantic assets to non-existent paths
    settings.checkpoints.grounding_dino = "/tmp/__nonexistent_gdino__.pth"
    settings.checkpoints.sam2 = "/tmp/__nonexistent_sam2__.pt"

    # Ensure the primary checkpoint resolves (mock it as existing)
    with patch(
        "anima_vis_occany.production.health.resolve_checkpoint_path",
        return_value="/fake/path.pth",
    ):
        report = compute_health(settings=settings)

    assert report.status == HealthStatus.DEGRADED
    assert not report.checks["semantic_assets_available"]
    assert report.checks["checkpoint_available"]


def test_health_unhealthy_without_checkpoint() -> None:
    """When the primary checkpoint is missing, status must be UNHEALTHY."""
    with patch(
        "anima_vis_occany.production.health.resolve_checkpoint_path",
        return_value=None,
    ):
        report = compute_health()

    assert report.status == HealthStatus.UNHEALTHY
    assert not report.checks["checkpoint_available"]


def test_export_manifest_script_help() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/export_manifest.py", "--help"],
        capture_output=True,
        text=True,
        cwd="/mnt/forge-data/modules/03_wave7/project_vis_occany",
    )
    assert result.returncode == 0


def test_validate_prod_script_help() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/validate_prod.py", "--help"],
        capture_output=True,
        text=True,
        cwd="/mnt/forge-data/modules/03_wave7/project_vis_occany",
    )
    assert result.returncode == 0
