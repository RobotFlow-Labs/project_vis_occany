"""Health-check utilities for VIS-OCCANY production readiness."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from anima_vis_occany.config import VisOccAnySettings, load_settings
from anima_vis_occany.device import get_backend
from anima_vis_occany.inference.checkpoints import resolve_checkpoint_path
from anima_vis_occany.version import __version__


class HealthStatus(StrEnum):
    """Tri-state health indicator."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNHEALTHY = "UNHEALTHY"


class HealthReport(BaseModel):
    """Structured health-check result."""

    status: HealthStatus
    module: str
    version: str
    backend: str
    checks: dict[str, bool]
    warnings: list[str]


def compute_health(
    settings: VisOccAnySettings | None = None,
) -> HealthReport:
    """Run production health checks and return a structured report.

    Checks performed
    ----------------
    * **checkpoint_available** -- the default checkpoint resolves to an existing
      file on disk.
    * **backend_detected** -- ``get_backend()`` returns a non-cpu backend, or the
      user explicitly set ``backend = "cpu"`` in the config (intentional CPU mode).
    * **semantic_assets_available** -- both GroundingDINO and SAM2 weight files
      exist at the configured paths.

    Status logic
    ------------
    * ``UNHEALTHY`` if the primary checkpoint is missing.
    * ``DEGRADED`` if only semantic assets are missing (geometry-only mode still
      works).
    * ``HEALTHY`` if all checks pass.
    """
    if settings is None:
        settings = load_settings()

    warnings: list[str] = []

    # -- checkpoint ---------------------------------------------------------
    ckpt_id = settings.checkpoints.default_checkpoint_id
    ckpt_available = resolve_checkpoint_path(ckpt_id, settings=settings) is not None
    if not ckpt_available:
        warnings.append(
            f"Primary checkpoint '{ckpt_id}' not found at "
            f"{settings.checkpoints.default_root}/{settings.checkpoints.primary_weights}"
        )

    # -- backend ------------------------------------------------------------
    backend = get_backend()
    intentional_cpu = settings.compute.backend == "cpu"
    backend_ok = backend != "cpu" or intentional_cpu
    if not backend_ok:
        warnings.append(
            "No accelerator detected (backend='cpu') and config does not specify cpu mode"
        )

    # -- semantic assets ----------------------------------------------------
    gdino_ok = Path(settings.checkpoints.grounding_dino).exists()
    sam2_ok = Path(settings.checkpoints.sam2).exists()
    semantic_ok = gdino_ok and sam2_ok
    if not gdino_ok:
        warnings.append(f"GroundingDINO weights missing: {settings.checkpoints.grounding_dino}")
    if not sam2_ok:
        warnings.append(f"SAM2 weights missing: {settings.checkpoints.sam2}")

    # -- aggregate ----------------------------------------------------------
    checks = {
        "checkpoint_available": ckpt_available,
        "backend_detected": backend_ok,
        "semantic_assets_available": semantic_ok,
    }

    if not ckpt_available:
        status = HealthStatus.UNHEALTHY
    elif not semantic_ok:
        status = HealthStatus.DEGRADED
    else:
        status = HealthStatus.HEALTHY

    return HealthReport(
        status=status,
        module="vis_occany",
        version=__version__,
        backend=backend,
        checks=checks,
        warnings=warnings,
    )
