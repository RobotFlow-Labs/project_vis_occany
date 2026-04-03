"""Pydantic v2 request / response models for the VIS-OCCANY API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class InferenceRequest(BaseModel):
    """Body accepted by ``POST /infer``."""

    mode: Literal["sequence", "monocular", "surround"] = Field(
        default="sequence",
        description="Inference mode: sequence | monocular | surround.",
    )
    checkpoint_id: str = Field(
        default="occany_must3r",
        description="Checkpoint identifier registered in the config.",
    )
    semantic_prompts: list[str] = Field(
        default_factory=list,
        description="Free-text prompts for open-vocabulary semantic labelling.",
    )
    height: int = Field(default=480, ge=1, description="Frame height in pixels.")
    width: int = Field(default=640, ge=1, description="Frame width in pixels.")
    num_frames: int = Field(
        default=6,
        ge=1,
        description="Number of synthetic frames to generate for the request.",
    )


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


class OccupancyResponse(BaseModel):
    """Result returned by ``POST /infer``."""

    shape: tuple[int, int, int] = Field(
        description="Voxel grid shape (X, Y, Z).",
    )
    occupancy_sum: float = Field(
        description="Sum of occupancy values (proxy for filled voxels).",
    )
    checkpoint_path: str | None = Field(
        default=None,
        description="Resolved path to the checkpoint used for this run.",
    )
    semantic_labels: list[str] = Field(
        default_factory=list,
        description="Labels for which semantic masks were produced.",
    )
    mode: str = Field(description="Inference mode that was executed.")


class HealthResponse(BaseModel):
    """Returned by ``GET /health``."""

    status: str = Field(default="ok")
    module: str = Field(default="VIS-OCCANY")
    backend: str = Field(default="cpu")
    version: str = Field(default="0.0.0")
    checkpoint_ready: bool = Field(default=False)


class ReadyResponse(BaseModel):
    """Returned by ``GET /ready``."""

    ready: bool
    module: str = Field(default="VIS-OCCANY")
    version: str = Field(default="0.0.0")
    weights_loaded: bool = Field(default=False)


class InfoResponse(BaseModel):
    """Returned by ``GET /info``."""

    module: str = Field(default="VIS-OCCANY")
    version: str = Field(default="0.0.0")
    backend: str = Field(default="cpu")
    supported_modes: list[str] = Field(
        default_factory=lambda: ["sequence", "monocular", "surround"],
    )
    paper_arxiv: str = Field(default="https://arxiv.org/abs/2603.23502")
