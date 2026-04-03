"""Conversion helpers between ROS2 messages and internal VIS-OCCANY types.

All functions work with plain dicts and numpy arrays so that tests can run
without a ROS2 installation.  When a real ROS2 pipeline is present the
caller wraps these dicts into proper message types before publishing.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from anima_vis_occany.types import InferenceMode

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_MODES: set[str] = {"sequence", "monocular", "surround"}


def _make_header(frame_id: str = "") -> dict[str, Any]:
    """Build a minimal header dict (mirrors ``std_msgs/Header``)."""
    now = time.time()
    sec = int(now)
    nanosec = int((now - sec) * 1e9)
    return {
        "frame_id": frame_id,
        "stamp": {"sec": sec, "nanosec": nanosec},
    }


# ---------------------------------------------------------------------------
# Inbound: ROS images -> internal Tensor
# ---------------------------------------------------------------------------


def frames_from_ros_images(
    images: list[np.ndarray],
    mode: str = "sequence",
) -> tuple[torch.Tensor, InferenceMode]:
    """Convert a list of numpy RGB images to a batched float32 tensor.

    Parameters
    ----------
    images:
        List of ``(H, W, 3)`` uint8 numpy arrays.
    mode:
        One of ``"sequence"``, ``"monocular"``, ``"surround"``.

    Returns
    -------
    tuple[torch.Tensor, InferenceMode]
        ``(tensor, mode)`` where *tensor* has shape ``[N, H, W, 3]`` and
        dtype ``float32`` with values normalised to ``[0, 1]``.

    Raises
    ------
    ValueError
        If *images* is empty, shapes are inconsistent, or *mode* is invalid.
    """
    if not images:
        raise ValueError("images list must not be empty")

    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")

    # Validate shapes
    ref_shape = images[0].shape
    if len(ref_shape) != 3 or ref_shape[2] != 3:
        raise ValueError(f"Each image must have shape (H, W, 3), got {ref_shape}")
    for idx, img in enumerate(images):
        if img.shape != ref_shape:
            raise ValueError(
                f"Image {idx} shape {img.shape} differs from image 0 shape {ref_shape}"
            )

    stacked = np.stack(images, axis=0)  # [N, H, W, 3]
    tensor = torch.from_numpy(stacked).float() / 255.0

    inferred_mode: InferenceMode = mode  # type: ignore[assignment]
    return tensor, inferred_mode


# ---------------------------------------------------------------------------
# Outbound: occupancy grid -> ROS-compatible dict
# ---------------------------------------------------------------------------


def occupancy_to_ros_msg(
    occupancy: torch.Tensor,
    frame_id: str = "",
) -> dict[str, Any]:
    """Serialise a 3-D occupancy grid to a plain dict.

    Parameters
    ----------
    occupancy:
        3-D tensor of shape ``(X, Y, Z)`` with float values.
    frame_id:
        Coordinate frame identifier (e.g. ``"map"``).

    Returns
    -------
    dict
        Keys: ``header``, ``shape``, ``data``, ``encoding``.
    """
    if occupancy.ndim != 3:
        raise ValueError(f"occupancy must be 3-D, got {occupancy.ndim}-D")

    data_np = occupancy.detach().cpu().float().numpy()
    return {
        "header": _make_header(frame_id),
        "shape": list(data_np.shape),
        "data": data_np.flatten().tolist(),
        "encoding": "float32",
    }


# ---------------------------------------------------------------------------
# Outbound: semantic masks -> ROS-compatible dict
# ---------------------------------------------------------------------------


def semantic_masks_to_ros_msg(
    masks: dict[str, torch.Tensor],
    frame_id: str = "",
) -> dict[str, Any]:
    """Serialise semantic masks to a plain dict.

    Parameters
    ----------
    masks:
        Mapping from label name to a tensor (arbitrary shape).
    frame_id:
        Coordinate frame identifier.

    Returns
    -------
    dict
        Keys: ``header``, ``labels``, ``masks`` (list of dicts each with
        ``shape`` and ``data``).
    """
    labels: list[str] = []
    mask_entries: list[dict[str, Any]] = []

    for label, tensor in masks.items():
        labels.append(label)
        data_np = tensor.detach().cpu().float().numpy()
        mask_entries.append(
            {
                "shape": list(data_np.shape),
                "data": data_np.flatten().tolist(),
            }
        )

    return {
        "header": _make_header(frame_id),
        "labels": labels,
        "masks": mask_entries,
    }
