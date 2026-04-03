"""Minimal serving surface for Gate 3 and local smoke tests."""

from __future__ import annotations

from fastapi import FastAPI

from anima_vis_occany.config import load_settings
from anima_vis_occany.device import get_backend

app = FastAPI(title="VIS-OCCANY")


@app.get("/health")
def health() -> dict[str, str]:
    settings = load_settings()
    return {
        "status": "ok",
        "module": settings.project.codename,
        "backend": get_backend(),
        "python": settings.project.python_version,
    }
