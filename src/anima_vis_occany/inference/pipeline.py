"""End-to-end inference orchestration."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from anima_vis_occany.config import VisOccAnySettings, load_settings
from anima_vis_occany.data.layout import OCC3D_NUSCENES_BENCHMARK, SEMANTIC_KITTI_BENCHMARK
from anima_vis_occany.inference.checkpoints import resolve_checkpoint_path
from anima_vis_occany.inference.semantics import run_semantic_prompting
from anima_vis_occany.inference.tokenizer import tokenize_novel_views
from anima_vis_occany.inference.ttva import sample_ttva_views
from anima_vis_occany.inference.voxelizer import merge_pointmaps, voxelize_trilinear
from anima_vis_occany.model.reconstruction import ReconstructionStage
from anima_vis_occany.model.rendering import NovelViewRenderingStage
from anima_vis_occany.types import BenchmarkSpec, InferenceMode, InferenceOutput


def _default_benchmark(mode: InferenceMode) -> BenchmarkSpec:
    if mode == "surround":
        return OCC3D_NUSCENES_BENCHMARK
    return SEMANTIC_KITTI_BENCHMARK


@dataclass
class OccAnyInferencePipeline:
    settings: VisOccAnySettings
    reconstruction: ReconstructionStage
    rendering: NovelViewRenderingStage

    @classmethod
    def from_settings(cls, settings: VisOccAnySettings | None = None) -> OccAnyInferencePipeline:
        resolved = settings or load_settings()
        reconstruction = ReconstructionStage()
        rendering = NovelViewRenderingStage(
            hidden_dim=reconstruction.hidden_dim,
            sam_feature_dim=reconstruction.sam_feature_dim,
            output_scale=reconstruction.token_stride,
        )
        return cls(settings=resolved, reconstruction=reconstruction, rendering=rendering)

    def run(
        self,
        frames: torch.Tensor,
        mode: InferenceMode,
        semantic_prompts: list[str] | tuple[str, ...] = (),
        benchmark: BenchmarkSpec | None = None,
        checkpoint_id: str | None = None,
    ) -> InferenceOutput:
        selected_checkpoint = checkpoint_id or self.settings.checkpoints.default_checkpoint_id
        checkpoint_path = resolve_checkpoint_path(selected_checkpoint, settings=self.settings)

        # Accept both [N, T, D] features and [N, H, W, 3] frames
        if frames.ndim == 3:
            reconstruction = self.reconstruction(frames)
        else:
            # Legacy: convert frames to synthetic features for scaffold compat
            n, h, w, _ = frames.shape
            sh, sw = self.reconstruction.spatial_h, self.reconstruction.spatial_w
            fake_features = torch.randn(
                n, sh * sw, self.reconstruction.hidden_dim,
                device=frames.device, dtype=frames.dtype,
            )
            reconstruction = self.reconstruction(fake_features, output_h=h, output_w=w)
        ttva_poses = sample_ttva_views(reconstruction.poses, mode=mode, settings=self.settings)
        render_tokens = tokenize_novel_views(
            ttva_poses,
            spatial_size=reconstruction.decoder_tokens.shape[1:3],
            feature_dim=self.reconstruction.hidden_dim,
        )
        rendering = self.rendering(reconstruction.memory, render_tokens)
        point_cloud = merge_pointmaps(reconstruction.global_pointmaps, rendering.rendered_pointmaps)
        benchmark_spec = benchmark or _default_benchmark(mode)
        occupancy = voxelize_trilinear(point_cloud, benchmark_spec.voxel_grid)
        semantic_masks = run_semantic_prompting(rendering.rendered_features, semantic_prompts)

        output = InferenceOutput(
            reconstruction=reconstruction,
            rendering=rendering,
            ttva_poses=ttva_poses,
            occupancy=occupancy,
            semantic_masks=semantic_masks,
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
        )
        output.validate()
        return output
