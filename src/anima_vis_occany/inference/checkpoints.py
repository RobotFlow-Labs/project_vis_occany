"""Checkpoint registry and resolution helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from anima_vis_occany.config import VisOccAnySettings, load_settings


@dataclass(frozen=True)
class CheckpointSpec:
    checkpoint_id: str
    hf_repo_id: str
    filename: str
    local_path: str
    auxiliary_files: dict[str, str] = field(default_factory=dict)


def _default_registry(settings: VisOccAnySettings) -> dict[str, CheckpointSpec]:
    root = Path(settings.checkpoints.default_root)
    return {
        "occany_must3r": CheckpointSpec(
            checkpoint_id="occany_must3r",
            hf_repo_id=settings.checkpoints.hf_repo_id,
            filename=settings.checkpoints.primary_weights,
            local_path=str(root / settings.checkpoints.primary_weights),
            auxiliary_files={
                "sam2": settings.checkpoints.sam2,
                "grounding_dino": settings.checkpoints.grounding_dino,
            },
        )
    }


_CHECKPOINTS: dict[str, CheckpointSpec] | None = None


def _get_registry(settings: VisOccAnySettings | None = None) -> dict[str, CheckpointSpec]:
    global _CHECKPOINTS
    if settings is not None:
        return _default_registry(settings)
    if _CHECKPOINTS is None:
        _CHECKPOINTS = _default_registry(load_settings())
    return _CHECKPOINTS


def get_checkpoint_spec(
    checkpoint_id: str,
    settings: VisOccAnySettings | None = None,
) -> CheckpointSpec:
    registry = _get_registry(settings)
    try:
        return registry[checkpoint_id]
    except KeyError as exc:
        raise KeyError(f"unknown checkpoint id: {checkpoint_id}") from exc


def resolve_checkpoint_path(
    checkpoint_id: str,
    settings: VisOccAnySettings | None = None,
) -> Path | None:
    spec = get_checkpoint_spec(checkpoint_id, settings=settings)
    candidate = Path(spec.local_path)
    if candidate.exists():
        return candidate
    return None
