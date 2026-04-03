"""CUDA-optimized inference pipeline — drops Python loops and uses GPU scatter_add."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from anima_vis_occany.config import VisOccAnySettings, load_settings
from anima_vis_occany.cuda.voxelizer_cuda import trilinear_voxelize_fused
from anima_vis_occany.data.layout import OCC3D_NUSCENES_BENCHMARK, SEMANTIC_KITTI_BENCHMARK
from anima_vis_occany.inference.checkpoints import get_checkpoint_spec, resolve_checkpoint_path
from anima_vis_occany.inference.semantics import run_semantic_prompting
from anima_vis_occany.inference.tokenizer import tokenize_novel_views
from anima_vis_occany.inference.ttva import sample_ttva_views
from anima_vis_occany.model.reconstruction import ReconstructionStage
from anima_vis_occany.model.rendering import NovelViewRenderingStage
from anima_vis_occany.types import BenchmarkSpec, InferenceMode, InferenceOutput


def _default_benchmark(mode: InferenceMode) -> BenchmarkSpec:
    if mode == "surround":
        return OCC3D_NUSCENES_BENCHMARK
    return SEMANTIC_KITTI_BENCHMARK


@dataclass
class CUDAInferencePipeline:
    """CUDA-optimized inference — vectorized voxelization, half-precision where safe."""

    settings: VisOccAnySettings
    reconstruction: ReconstructionStage
    rendering: NovelViewRenderingStage
    device: torch.device
    use_amp: bool = True

    @classmethod
    def from_settings(
        cls,
        settings: VisOccAnySettings | None = None,
        device: str | torch.device = "cuda",
    ) -> CUDAInferencePipeline:
        resolved = settings or load_settings()
        dev = torch.device(device)

        reconstruction = ReconstructionStage().to(dev)
        rendering = NovelViewRenderingStage(
            hidden_dim=reconstruction.hidden_dim,
            sam_feature_dim=reconstruction.sam_feature_dim,
            output_scale=reconstruction.token_stride,
        ).to(dev)

        return cls(
            settings=resolved,
            reconstruction=reconstruction,
            rendering=rendering,
            device=dev,
        )

    @torch.inference_mode()
    def run(
        self,
        frames: torch.Tensor,
        mode: InferenceMode,
        semantic_prompts: list[str] | tuple[str, ...] = (),
        benchmark: BenchmarkSpec | None = None,
        checkpoint_id: str | None = None,
    ) -> InferenceOutput:
        selected_checkpoint = checkpoint_id or self.settings.checkpoints.default_checkpoint_id
        checkpoint_spec = get_checkpoint_spec(selected_checkpoint, settings=self.settings)
        checkpoint_path = resolve_checkpoint_path(selected_checkpoint, settings=self.settings)

        frames_gpu = frames.to(self.device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=self.use_amp):
            reconstruction = self.reconstruction(frames_gpu)

            ttva_poses = sample_ttva_views(reconstruction.poses, mode=mode, settings=self.settings)

            render_tokens = tokenize_novel_views(
                ttva_poses,
                spatial_size=reconstruction.decoder_tokens.shape[1:3],
                feature_dim=self.reconstruction.hidden_dim,
            )

            rendering = self.rendering(reconstruction.memory, render_tokens)

        # Voxelization in fp32 for accuracy — uses CUDA scatter_add
        benchmark_spec = benchmark or _default_benchmark(mode)
        occupancy = trilinear_voxelize_fused(
            reconstruction.global_pointmaps.float(),
            rendering.rendered_pointmaps.float(),
            benchmark_spec.voxel_grid,
            recon_confidence=reconstruction.confidence,
            render_confidence=rendering.rendered_confidence,
        )

        semantic_masks = run_semantic_prompting(rendering.rendered_features, semantic_prompts)

        output = InferenceOutput(
            reconstruction=reconstruction,
            rendering=rendering,
            ttva_poses=ttva_poses,
            occupancy=occupancy,
            semantic_masks=semantic_masks,
            checkpoint_path=(
                str(checkpoint_path) if checkpoint_path is not None else checkpoint_spec.local_path
            ),
        )
        output.validate()
        return output

    def benchmark(
        self,
        mode: InferenceMode = "sequence",
        height: int = 480,
        width: int = 640,
        num_frames: int = 6,
        warmup: int = 3,
        iterations: int = 10,
    ) -> dict[str, float]:
        """Benchmark end-to-end inference latency."""
        frames = torch.randn(num_frames, height, width, 3, device=self.device)

        for _ in range(warmup):
            self.run(frames, mode=mode)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(iterations):
            self.run(frames, mode=mode)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        avg_ms = (elapsed / iterations) * 1000
        return {
            "avg_latency_ms": round(avg_ms, 2),
            "fps": round(1000.0 / avg_ms, 2),
            "mode": mode,
            "input_shape": f"[{num_frames}, {height}, {width}, 3]",
            "device": str(self.device),
            "amp": self.use_amp,
        }
