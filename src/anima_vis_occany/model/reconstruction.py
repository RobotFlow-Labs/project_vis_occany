"""Reconstruction-stage wrapper for the shared encoder/decoder path."""

from __future__ import annotations

import torch
from torch import nn

from anima_vis_occany.model.heads import ConfidenceHead, PointmapHead, PoseHead
from anima_vis_occany.model.memory import accumulate_scene_memory
from anima_vis_occany.model.segmentation import SegmentationHead
from anima_vis_occany.types import ReconstructionOutput


class ReconstructionStage(nn.Module):
    """Mac-safe scaffold that preserves the paper's reconstruction interfaces."""

    def __init__(
        self, hidden_dim: int = 64, sam_feature_dim: int = 64, token_stride: int = 4
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.sam_feature_dim = sam_feature_dim
        self.token_stride = token_stride

        mid_dim = max(hidden_dim // 2, 16)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, mid_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.sam_head = SegmentationHead(hidden_dim, sam_feature_dim)
        self.global_pointmap_head = PointmapHead(hidden_dim)
        self.local_pointmap_head = PointmapHead(hidden_dim)
        self.confidence_head = ConfidenceHead(hidden_dim)
        self.pose_head = PoseHead(hidden_dim)

    def forward(self, frames: torch.Tensor) -> ReconstructionOutput:
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError("frames must be [N, H, W, 3]")

        batch, height, width, _ = frames.shape
        image_tensor = frames.float().permute(0, 3, 1, 2)
        encoder_features = self.encoder(image_tensor)
        decoder_tokens = encoder_features.permute(0, 2, 3, 1)
        sam_features = self.sam_head(encoder_features)
        global_pointmaps = self.global_pointmap_head(encoder_features, output_size=(height, width))
        local_pointmaps = self.local_pointmap_head(encoder_features, output_size=(height, width))
        confidence = self.confidence_head(encoder_features, output_size=(height, width))
        poses = self.pose_head(encoder_features)
        memory = accumulate_scene_memory(decoder_tokens)

        full_res_features = encoder_features
        downsampled_features = torch.nn.functional.interpolate(
            encoder_features,
            size=(
                max(encoder_features.shape[-2] // 2, 1),
                max(encoder_features.shape[-1] // 2, 1),
            ),
            mode="bilinear",
            align_corners=False,
        )
        output = ReconstructionOutput(
            sam_features=sam_features,
            global_pointmaps=global_pointmaps,
            local_pointmaps=local_pointmaps,
            confidence=confidence,
            poses=poses,
            decoder_tokens=decoder_tokens,
            memory=memory,
            encoder_features=(full_res_features, downsampled_features),
        )
        output.validate()
        if output.sequence_length != batch:
            raise ValueError("reconstruction output sequence length does not match input batch")
        return output
