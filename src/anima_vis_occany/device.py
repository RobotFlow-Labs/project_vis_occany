"""Backend detection shared by local Mac and future CUDA hosts."""

from __future__ import annotations

import os
from typing import Any


def _detect_backend() -> str:
    backend = os.environ.get("ANIMA_BACKEND", "auto").lower()
    if backend != "auto":
        return backend

    try:
        import torch
    except ImportError:
        pass
    else:
        if torch.cuda.is_available():
            return "cuda"

    try:
        import mlx.core as mx  # noqa: F401
    except ImportError:
        pass
    else:
        return "mlx"

    return "cpu"


BACKEND = _detect_backend()


def get_backend() -> str:
    return BACKEND


def get_device() -> Any:
    if BACKEND == "mlx":
        import mlx.core as mx

        return mx.default_device()

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for cpu/cuda execution") from exc

    return torch.device("cuda" if BACKEND == "cuda" else "cpu")
