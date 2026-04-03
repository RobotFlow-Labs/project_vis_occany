"""Reusable prediction heads for geometry, confidence, and pose."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


class PointmapHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        hidden = hidden_channels or in_channels
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 3, kernel_size=1),
        )

    def forward(self, features: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        pointmap = self.layers(features)
        pointmap = F.interpolate(pointmap, size=output_size, mode="bilinear", align_corners=False)
        return pointmap.permute(0, 2, 3, 1)


class ConfidenceHead(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_channels, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        confidence = self.layers(features)
        confidence = F.interpolate(
            confidence, size=output_size, mode="bilinear", align_corners=False
        )
        return confidence.squeeze(1).sigmoid()


class PoseHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        hidden = hidden_channels or max(in_channels, 32)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, 7),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(features)
        return self.mlp(pooled)
