"""Deployment manifest builder for VIS-OCCANY."""

from __future__ import annotations

from pydantic import BaseModel

from anima_vis_occany.config import VisOccAnySettings, load_settings
from anima_vis_occany.data.layout import ANIMA_TARGETS, PAPER_TARGETS
from anima_vis_occany.device import get_backend
from anima_vis_occany.inference.checkpoints import get_checkpoint_spec, resolve_checkpoint_path
from anima_vis_occany.version import __version__


class CheckpointEntry(BaseModel):
    """Single checkpoint record in the manifest."""

    checkpoint_id: str
    hf_repo_id: str
    filename: str
    local_path: str
    exists: bool


class BenchmarkTarget(BaseModel):
    """Paper / ANIMA target metric pair."""

    name: str
    metric: str
    paper_value: float
    anima_target: float


class DeploymentManifest(BaseModel):
    """Full deployment manifest for the VIS-OCCANY module."""

    module_name: str = "vis_occany"
    codename: str = "VIS-OCCANY"
    version: str
    backend: str
    checkpoints: list[CheckpointEntry]
    benchmark_targets: list[BenchmarkTarget]
    runtime_defaults: dict[str, str | int | float]


def _metric_kind(name: str) -> str:
    """Extract the metric kind (iou / miou / miousc) from a target key."""
    parts = name.rsplit("_", maxsplit=1)
    return parts[-1] if len(parts) > 1 else name


def _build_checkpoint_entries(
    settings: VisOccAnySettings,
) -> list[CheckpointEntry]:
    """Build checkpoint entries from the settings registry."""
    ckpt_id = settings.checkpoints.default_checkpoint_id
    spec = get_checkpoint_spec(ckpt_id, settings=settings)
    resolved = resolve_checkpoint_path(ckpt_id, settings=settings)
    return [
        CheckpointEntry(
            checkpoint_id=spec.checkpoint_id,
            hf_repo_id=spec.hf_repo_id,
            filename=spec.filename,
            local_path=spec.local_path,
            exists=resolved is not None,
        ),
    ]


def _build_benchmark_targets() -> list[BenchmarkTarget]:
    """Combine PAPER_TARGETS and ANIMA_TARGETS into BenchmarkTarget list."""
    targets: list[BenchmarkTarget] = []
    for key, anima_val in ANIMA_TARGETS.items():
        paper_val = PAPER_TARGETS.get(key, anima_val)
        targets.append(
            BenchmarkTarget(
                name=key,
                metric=_metric_kind(key),
                paper_value=paper_val,
                anima_target=anima_val,
            ),
        )
    return targets


def _build_runtime_defaults(settings: VisOccAnySettings) -> dict[str, str | int | float]:
    """Collect runtime defaults from settings."""
    return {
        "precision": settings.compute.precision,
        "sequence_n_fwd": settings.inference.sequence_n_fwd,
        "sequence_forward_shift_m": settings.inference.sequence_forward_shift_m,
        "monocular_n_fwd": settings.inference.monocular_n_fwd,
        "monocular_forward_shift_m": settings.inference.monocular_forward_shift_m,
        "lateral_shift_m": settings.inference.lateral_shift_m,
    }


def build_manifest(
    settings: VisOccAnySettings | None = None,
) -> DeploymentManifest:
    """Build the full deployment manifest.

    Parameters
    ----------
    settings:
        Optional pre-loaded settings.  Defaults to ``load_settings()``.

    Returns
    -------
    DeploymentManifest
        Populated manifest ready for JSON serialization.
    """
    if settings is None:
        settings = load_settings()

    return DeploymentManifest(
        version=__version__,
        backend=get_backend(),
        checkpoints=_build_checkpoint_entries(settings),
        benchmark_targets=_build_benchmark_targets(),
        runtime_defaults=_build_runtime_defaults(settings),
    )
