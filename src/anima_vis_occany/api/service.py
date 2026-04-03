"""Thin service layer that wraps :class:`OccAnyInferencePipeline`."""

from __future__ import annotations

import logging

import torch

from anima_vis_occany.api.schemas import (
    HealthResponse,
    InferenceRequest,
    InfoResponse,
    OccupancyResponse,
    ReadyResponse,
)
from anima_vis_occany.config import VisOccAnySettings, load_settings
from anima_vis_occany.device import get_backend
from anima_vis_occany.inference.pipeline import OccAnyInferencePipeline
from anima_vis_occany.version import __version__

logger = logging.getLogger(__name__)


class InferenceService:
    """Stateful wrapper around the inference pipeline.

    Created once at application startup (inside the FastAPI *lifespan*) and
    shared across requests.
    """

    def __init__(self, settings: VisOccAnySettings | None = None) -> None:
        self._settings = settings or load_settings()
        logger.info("Initialising OccAnyInferencePipeline ...")
        self._pipeline = OccAnyInferencePipeline.from_settings(self._settings)
        logger.info("Pipeline ready.")

    # --------------------------------------------------------------------- #
    # Inference
    # --------------------------------------------------------------------- #

    def run(self, request: InferenceRequest) -> OccupancyResponse:
        """Create synthetic frames, run the pipeline, and return a response."""
        frames = torch.randint(
            0,
            256,
            (request.num_frames, request.height, request.width, 3),
            dtype=torch.uint8,
        )

        output = self._pipeline.run(
            frames=frames,
            mode=request.mode,  # type: ignore[arg-type]
            semantic_prompts=request.semantic_prompts,
            checkpoint_id=request.checkpoint_id,
        )

        occupancy = output.occupancy
        return OccupancyResponse(
            shape=(occupancy.shape[0], occupancy.shape[1], occupancy.shape[2]),
            occupancy_sum=float(occupancy.sum().item()),
            checkpoint_path=output.checkpoint_path,
            semantic_labels=list(output.semantic_masks.keys()),
            mode=request.mode,
        )

    # --------------------------------------------------------------------- #
    # Health / readiness / info
    # --------------------------------------------------------------------- #

    def health(self) -> HealthResponse:
        """Return current health status."""
        return HealthResponse(
            status="ok",
            module=self._settings.project.codename,
            backend=get_backend(),
            version=__version__,
            checkpoint_ready=self._pipeline is not None,
        )

    def ready(self) -> ReadyResponse:
        """Return readiness probe."""
        pipeline_ok = self._pipeline is not None
        return ReadyResponse(
            ready=pipeline_ok,
            module=self._settings.project.codename,
            version=__version__,
            weights_loaded=pipeline_ok,
        )

    def info(self) -> InfoResponse:
        """Return static module metadata."""
        return InfoResponse(
            module=self._settings.project.codename,
            version=__version__,
            backend=get_backend(),
            supported_modes=["sequence", "monocular", "surround"],
            paper_arxiv=f"https://arxiv.org/abs/{self._settings.project.paper_arxiv}",
        )
