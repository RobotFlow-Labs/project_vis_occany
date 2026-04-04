"""DINOv2-based reconstruction stage for OccAny.

Replaces the scaffold 3-Conv2d encoder with a frozen DINOv2-Small backbone
that accepts pre-computed features [N, 512, 384] from the shared_infra cache.
A lightweight transformer decoder processes the features before prediction heads.
"""

from __future__ import annotations

import torch
from torch import nn

from anima_vis_occany.model.heads import ConfidenceHead, PointmapHead, PoseHead
from anima_vis_occany.model.memory import accumulate_scene_memory
from anima_vis_occany.model.segmentation import SegmentationHead
from anima_vis_occany.types import ReconstructionOutput


class TransformerDecoderBlock(nn.Module):
    """Single transformer block with self-attention + FFN."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.attn(normed, normed, normed, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class ReconstructionStage(nn.Module):
    """DINOv2-based reconstruction with transformer decoder and prediction heads.

    Accepts pre-computed DINOv2-Small features [N, 512, 384] from the cache.
    The decoder processes these into spatial feature maps, then prediction heads
    produce pointmaps, confidence, poses, and SAM-style features.
    """

    def __init__(
        self,
        hidden_dim: int = 384,
        sam_feature_dim: int = 64,
        token_stride: int = 14,
        decoder_depth: int = 6,
        decoder_heads: int = 6,
        spatial_h: int = 16,
        spatial_w: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.sam_feature_dim = sam_feature_dim
        self.token_stride = token_stride
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w

        # Learned positional embeddings for spatial grid
        self.pos_embed = nn.Parameter(
            torch.randn(1, spatial_h * spatial_w, hidden_dim) * 0.02
        )

        # Transformer decoder
        self.decoder = nn.ModuleList([
            TransformerDecoderBlock(hidden_dim, decoder_heads)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(hidden_dim)

        # Projection from token space to conv-compatible feature maps
        self.to_conv = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # Prediction heads (operate on [N, C, H, W] feature maps)
        self.sam_head = SegmentationHead(hidden_dim, sam_feature_dim)
        self.global_pointmap_head = PointmapHead(hidden_dim)
        self.local_pointmap_head = PointmapHead(hidden_dim)
        self.confidence_head = ConfidenceHead(hidden_dim)
        self.pose_head = PoseHead(hidden_dim)

    def forward(
        self,
        features: torch.Tensor,
        output_h: int = 224,
        output_w: int = 448,
    ) -> ReconstructionOutput:
        """Forward pass from pre-computed DINOv2 features.

        Args:
            features: [N, num_tokens, dim] DINOv2 patch tokens (e.g. [N, 512, 384]).
            output_h: Target output height for pointmaps/confidence.
            output_w: Target output width for pointmaps/confidence.

        Returns:
            ReconstructionOutput with all predictions.
        """
        if features.ndim != 3:
            raise ValueError(f"features must be [N, T, D], got {features.shape}")

        batch, num_tokens, dim = features.shape

        # Pad/truncate tokens to match spatial grid
        target_tokens = self.spatial_h * self.spatial_w
        if num_tokens > target_tokens:
            features = features[:, :target_tokens, :]
        elif num_tokens < target_tokens:
            pad = torch.zeros(
                batch, target_tokens - num_tokens, dim,
                device=features.device, dtype=features.dtype,
            )
            features = torch.cat([features, pad], dim=1)

        # Add positional embeddings
        x = features + self.pos_embed

        # Run decoder
        for block in self.decoder:
            x = block(x)
        x = self.decoder_norm(x)

        # Store decoder tokens for memory
        decoder_tokens = x.reshape(batch, self.spatial_h, self.spatial_w, dim)

        # Project to conv features [N, C, H, W]
        conv_input = self.to_conv(x)
        encoder_features = conv_input.reshape(
            batch, self.spatial_h, self.spatial_w, dim
        ).permute(0, 3, 1, 2)

        # Prediction heads
        sam_features = self.sam_head(encoder_features)
        global_pointmaps = self.global_pointmap_head(
            encoder_features, output_size=(output_h, output_w)
        )
        local_pointmaps = self.local_pointmap_head(
            encoder_features, output_size=(output_h, output_w)
        )
        confidence = self.confidence_head(
            encoder_features, output_size=(output_h, output_w)
        )
        poses = self.pose_head(encoder_features)

        # Scene memory
        memory = accumulate_scene_memory(decoder_tokens)

        # Multi-scale features for distillation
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
        return output
