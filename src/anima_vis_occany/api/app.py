"""FastAPI application with lifespan-managed inference service."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from anima_vis_occany.api.schemas import (
    HealthResponse,
    InferenceRequest,
    InfoResponse,
    OccupancyResponse,
    ReadyResponse,
)
from anima_vis_occany.api.service import InferenceService
from anima_vis_occany.version import __version__

logger = logging.getLogger(__name__)

_service: InferenceService | None = None


# --------------------------------------------------------------------------- #
# Lifespan
# --------------------------------------------------------------------------- #


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialise the :class:`InferenceService` on startup and tear down on shutdown."""
    global _service  # noqa: PLW0603
    logger.info("VIS-OCCANY API starting up ...")
    _service = InferenceService()
    logger.info("VIS-OCCANY API ready.")
    yield
    logger.info("VIS-OCCANY API shutting down.")
    _service = None


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

app = FastAPI(
    title="VIS-OCCANY",
    version=__version__,
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness probe."""
    if _service is None:
        return HealthResponse(status="starting", version=__version__)
    return _service.health()


@app.get("/ready", response_model=ReadyResponse)
def ready() -> ReadyResponse | JSONResponse:
    """Readiness probe — returns 503 when the service is not yet initialised."""
    if _service is None:
        return JSONResponse(
            status_code=503,
            content=ReadyResponse(ready=False, version=__version__).model_dump(),
        )
    resp = _service.ready()
    if not resp.ready:
        return JSONResponse(status_code=503, content=resp.model_dump())
    return resp


@app.get("/info", response_model=InfoResponse)
def info() -> InfoResponse:
    """Static module metadata."""
    if _service is None:
        return InfoResponse(version=__version__)
    return _service.info()


@app.post("/infer", response_model=OccupancyResponse)
def infer(request: InferenceRequest) -> OccupancyResponse:
    """Run 3-D occupancy inference and return aggregated results."""
    if _service is None:
        return JSONResponse(  # type: ignore[return-value]
            status_code=503,
            content={"detail": "Service not ready."},
        )
    return _service.run(request)
