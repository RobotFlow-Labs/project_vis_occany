"""Typed contracts for VIS-OCCANY data, outputs, and losses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch


InferenceMode = Literal["sequence", "monocular", "surround"]


@dataclass(frozen=True)
class VoxelGridSpec:
    shape: tuple[int, int, int]
    voxel_size_m: float
    origin_m: tuple[float, float, float]
    semantic_classes: tuple[str, ...]

    @property
    def ndim(self) -> int:
        return len(self.shape)


@dataclass
class FrameBundle:
    frames: torch.Tensor
    mode: InferenceMode
    frame_rate_hz: int
    camera_names: tuple[str, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.frames.ndim != 4:
            raise ValueError("frames must be shaped as [N, H, W, C]")
        if self.frames.shape[-1] != 3:
            raise ValueError("frames must end with RGB channels")
        if self.mode == "monocular" and self.frames.shape[0] != 1:
            raise ValueError("monocular mode expects exactly one frame")


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    voxel_grid: VoxelGridSpec
    sequence_length: int
    supported_modes: tuple[InferenceMode, ...]


@dataclass
class OccupancySample:
    bundle: FrameBundle
    benchmark: BenchmarkSpec
    lidar_points: torch.Tensor | None = None


@dataclass
class ReconstructionOutput:
    sam_features: torch.Tensor
    global_pointmaps: torch.Tensor
    local_pointmaps: torch.Tensor
    confidence: torch.Tensor
    poses: torch.Tensor
    decoder_tokens: torch.Tensor
    memory: torch.Tensor
    encoder_features: tuple[torch.Tensor, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.sam_features.ndim != 4:
            raise ValueError("sam_features must be [N, H', W', C]")
        if self.global_pointmaps.ndim != 4 or self.global_pointmaps.shape[-1] != 3:
            raise ValueError("global_pointmaps must be [N, H, W, 3]")
        if self.local_pointmaps.shape != self.global_pointmaps.shape:
            raise ValueError("local_pointmaps must match global_pointmaps")
        if self.confidence.shape != self.global_pointmaps.shape[:-1]:
            raise ValueError("confidence must be [N, H, W]")
        if self.poses.ndim != 2 or self.poses.shape[-1] != 7:
            raise ValueError("poses must be [N, 7]")
        if self.decoder_tokens.shape[:-1] != self.sam_features.shape[:-1]:
            raise ValueError("decoder_tokens and sam_features must share [N, H', W']")
        if self.memory.ndim != 3:
            raise ValueError("memory must be [H', W', C_total]")

    @property
    def sequence_length(self) -> int:
        return self.global_pointmaps.shape[0]


@dataclass
class RenderingOutput:
    rendered_features: torch.Tensor
    rendered_pointmaps: torch.Tensor
    rendered_confidence: torch.Tensor
    fused_tokens: torch.Tensor
    student_features: tuple[torch.Tensor, ...] = field(default_factory=tuple)
    teacher_features: tuple[torch.Tensor, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.rendered_features.ndim != 4:
            raise ValueError("rendered_features must be [N, H', W', C]")
        if self.rendered_pointmaps.ndim != 4 or self.rendered_pointmaps.shape[-1] != 3:
            raise ValueError("rendered_pointmaps must be [N, H, W, 3]")
        if self.rendered_confidence.shape != self.rendered_pointmaps.shape[:-1]:
            raise ValueError("rendered_confidence must be [N, H, W]")
        if self.fused_tokens.ndim != 4:
            raise ValueError("fused_tokens must be [N, H', W', C]")


@dataclass
class InferenceOutput:
    reconstruction: ReconstructionOutput
    rendering: RenderingOutput
    ttva_poses: torch.Tensor
    occupancy: torch.Tensor
    semantic_masks: dict[str, torch.Tensor] = field(default_factory=dict)
    checkpoint_path: str | None = None

    def validate(self) -> None:
        self.reconstruction.validate()
        self.rendering.validate()
        if self.ttva_poses.ndim != 2 or self.ttva_poses.shape[-1] != 7:
            raise ValueError("ttva_poses must be [N, 7]")
        if self.occupancy.ndim != 3:
            raise ValueError("occupancy must be a 3D voxel grid")
