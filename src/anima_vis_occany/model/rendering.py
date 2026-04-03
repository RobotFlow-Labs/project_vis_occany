"""Novel-view rendering stage scaffold."""

from __future__ import annotations

import math

import torch
from torch import nn

from anima_vis_occany.model.heads import ConfidenceHead, PointmapHead
from anima_vis_occany.model.segmentation import SegmentationHead
from anima_vis_occany.types import RenderingOutput


def _square_like_dims(token_count: int) -> tuple[int, int]:
    side = int(math.sqrt(token_count))
    while side > 1 and token_count % side != 0:
        side -= 1
    return side, max(token_count // side, 1)


class NovelViewRenderingStage(nn.Module):
    def __init__(
        self, hidden_dim: int = 64, sam_feature_dim: int = 64, output_scale: int = 4
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.sam_feature_dim = sam_feature_dim
        self.output_scale = output_scale

        self.token_projection = nn.LazyLinear(hidden_dim)
        self._memory_proj_cache: nn.Conv2d | None = None
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.feature_head = SegmentationHead(hidden_dim, sam_feature_dim)
        self.pointmap_head = PointmapHead(hidden_dim)
        self.confidence_head = ConfidenceHead(hidden_dim)

    def _tokens_to_grid(
        self, render_tokens: torch.Tensor, spatial_size: tuple[int, int]
    ) -> torch.Tensor:
        if render_tokens.ndim == 4:
            return self.token_projection(render_tokens).permute(0, 3, 1, 2)
        if render_tokens.ndim != 3:
            raise ValueError("render_tokens must be [N, T, D] or [N, H', W', D]")

        batch, token_count, _ = render_tokens.shape
        projected = self.token_projection(render_tokens)
        target_tokens = spatial_size[0] * spatial_size[1]
        if token_count < target_tokens:
            repeats = math.ceil(target_tokens / token_count)
            projected = projected.repeat(1, repeats, 1)
        projected = projected[:, :target_tokens, :]
        return projected.reshape(batch, spatial_size[0], spatial_size[1], self.hidden_dim).permute(
            0, 3, 1, 2
        )

    def forward(self, memory: torch.Tensor, render_tokens: torch.Tensor) -> RenderingOutput:
        if memory.ndim != 3:
            raise ValueError("memory must be [H', W', C_total]")

        mem_input = memory.permute(2, 0, 1).unsqueeze(0)
        in_ch = mem_input.shape[1]
        if self._memory_proj_cache is None or self._memory_proj_cache.in_channels != in_ch:
            self._memory_proj_cache = nn.Conv2d(in_ch, self.hidden_dim, kernel_size=1).to(
                mem_input.device
            )
        memory_features = self._memory_proj_cache(mem_input)
        spatial_size = (memory_features.shape[-2], memory_features.shape[-1])
        token_grid = self._tokens_to_grid(render_tokens, spatial_size)
        expanded_memory = memory_features.expand(token_grid.shape[0], -1, -1, -1)
        fused_features = self.fusion(torch.cat([expanded_memory, token_grid], dim=1))

        output_size = (spatial_size[0] * self.output_scale, spatial_size[1] * self.output_scale)
        rendered_features = self.feature_head(fused_features)
        rendered_pointmaps = self.pointmap_head(fused_features, output_size=output_size)
        rendered_confidence = self.confidence_head(fused_features, output_size=output_size)
        pooled_teacher = torch.nn.functional.avg_pool2d(memory_features, kernel_size=1)

        output = RenderingOutput(
            rendered_features=rendered_features,
            rendered_pointmaps=rendered_pointmaps,
            rendered_confidence=rendered_confidence,
            fused_tokens=fused_features.permute(0, 2, 3, 1),
            student_features=(fused_features,),
            teacher_features=(pooled_teacher.expand(token_grid.shape[0], -1, -1, -1),),
        )
        output.validate()
        return output
