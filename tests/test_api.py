"""Tests for the VIS-OCCANY FastAPI layer."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

# Ensure the submodule is loaded, then grab the real module object
# (not the FastAPI app re-exported by the package __init__).
import anima_vis_occany.api.app  # noqa: F401
from anima_vis_occany.api.schemas import InferenceRequest

_APP_MODULE = sys.modules["anima_vis_occany.api.app"]


def _make_mock_service() -> MagicMock:
    """Return a mock :class:`InferenceService` with plausible responses."""
    svc = MagicMock()
    svc.health.return_value = MagicMock(
        status="ok",
        module="VIS-OCCANY",
        backend="cpu",
        version="0.1.0",
        checkpoint_ready=True,
        model_dump=lambda: {
            "status": "ok",
            "module": "VIS-OCCANY",
            "backend": "cpu",
            "version": "0.1.0",
            "checkpoint_ready": True,
        },
    )
    svc.ready.return_value = MagicMock(
        ready=True,
        module="VIS-OCCANY",
        version="0.1.0",
        weights_loaded=True,
        model_dump=lambda: {
            "ready": True,
            "module": "VIS-OCCANY",
            "version": "0.1.0",
            "weights_loaded": True,
        },
    )
    svc.info.return_value = MagicMock(
        module="VIS-OCCANY",
        version="0.1.0",
        backend="cpu",
        supported_modes=["sequence", "monocular", "surround"],
        paper_arxiv="https://arxiv.org/abs/2603.23502",
        model_dump=lambda: {
            "module": "VIS-OCCANY",
            "version": "0.1.0",
            "backend": "cpu",
            "supported_modes": ["sequence", "monocular", "surround"],
            "paper_arxiv": "https://arxiv.org/abs/2603.23502",
        },
    )

    def _mock_run(request: InferenceRequest) -> MagicMock:
        labels = list(request.semantic_prompts) if request.semantic_prompts else []
        resp = MagicMock(
            shape=(200, 200, 16),
            occupancy_sum=42.0,
            checkpoint_path=None,
            semantic_labels=labels,
            mode=request.mode,
        )
        return resp

    svc.run.side_effect = _mock_run
    return svc


@pytest.fixture()
def client() -> TestClient:
    """Create a test client with the service pre-initialised via mock."""
    mock_svc = _make_mock_service()
    original = _APP_MODULE._service  # type: ignore[attr-defined]
    _APP_MODULE._service = mock_svc  # type: ignore[attr-defined]
    try:
        yield TestClient(_APP_MODULE.app, raise_server_exceptions=True)  # type: ignore[attr-defined]
    finally:
        _APP_MODULE._service = original  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["module"] == "VIS-OCCANY"


def test_ready_endpoint(client: TestClient) -> None:
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ready"] is True


def test_info_endpoint(client: TestClient) -> None:
    resp = client.get("/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["module"] == "VIS-OCCANY"
    assert "sequence" in body["supported_modes"]
    assert "monocular" in body["supported_modes"]
    assert "surround" in body["supported_modes"]


def test_infer_endpoint(client: TestClient) -> None:
    resp = client.post("/infer", json={"mode": "sequence", "num_frames": 4})
    assert resp.status_code == 200
    body = resp.json()
    assert "shape" in body
    assert len(body["shape"]) == 3


def test_infer_with_prompts(client: TestClient) -> None:
    resp = client.post(
        "/infer",
        json={
            "mode": "monocular",
            "semantic_prompts": ["car", "pedestrian"],
            "num_frames": 1,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "car" in body["semantic_labels"]
    assert "pedestrian" in body["semantic_labels"]
