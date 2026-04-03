"""Profile VIS-OCCANY inference pipeline to identify CUDA bottlenecks.

Usage:
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/profile_pipeline.py
"""

from __future__ import annotations

import argparse
import sys
import time

import torch


def profile_voxelizer(device: torch.device, warmup: int = 3, iters: int = 20) -> dict:
    """Compare Python-loop vs CUDA-vectorized voxelizer."""
    from anima_vis_occany.cuda.voxelizer_cuda import trilinear_voxelize_cuda
    from anima_vis_occany.data.layout import SEMANTIC_KITTI_GRID
    from anima_vis_occany.inference.voxelizer import voxelize_trilinear

    grid = SEMANTIC_KITTI_GRID
    pts = torch.randn(50_000, 3, device=device) * 10.0

    # Warmup
    for _ in range(warmup):
        voxelize_trilinear(pts, grid)
        trilinear_voxelize_cuda(pts, grid)
    torch.cuda.synchronize()

    # Python loop version
    start = time.perf_counter()
    for _ in range(iters):
        voxelize_trilinear(pts, grid)
    torch.cuda.synchronize()
    python_ms = (time.perf_counter() - start) / iters * 1000

    # CUDA vectorized version
    start = time.perf_counter()
    for _ in range(iters):
        trilinear_voxelize_cuda(pts, grid)
    torch.cuda.synchronize()
    cuda_ms = (time.perf_counter() - start) / iters * 1000

    return {
        "python_loop_ms": round(python_ms, 2),
        "cuda_vectorized_ms": round(cuda_ms, 2),
        "speedup": round(python_ms / cuda_ms, 1) if cuda_ms > 0 else float("inf"),
        "num_points": 50_000,
    }


def profile_reconstruction(device: torch.device, warmup: int = 3, iters: int = 10) -> dict:
    """Profile reconstruction stage latency."""
    from anima_vis_occany.model.reconstruction import ReconstructionStage

    model = ReconstructionStage().to(device).eval()
    frames = torch.randn(6, 128, 192, 3, device=device)

    for _ in range(warmup):
        with torch.no_grad():
            model(frames)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad():
            model(frames)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters * 1000

    return {"reconstruction_ms": round(elapsed, 2), "input_shape": "6x128x192x3"}


def profile_rendering(device: torch.device, warmup: int = 3, iters: int = 10) -> dict:
    """Profile rendering stage latency."""
    from anima_vis_occany.model.rendering import NovelViewRenderingStage

    model = NovelViewRenderingStage().to(device).eval()
    memory = torch.randn(32, 48, 64, device=device)
    tokens = torch.randn(10, 32, 48, 64, device=device)

    for _ in range(warmup):
        with torch.no_grad():
            model(memory, tokens)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad():
            model(memory, tokens)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters * 1000

    return {"rendering_ms": round(elapsed, 2), "num_views": 10}


def profile_end_to_end(device: torch.device, warmup: int = 3, iters: int = 5) -> dict:
    """Profile full CUDA pipeline."""
    from anima_vis_occany.cuda.pipeline_cuda import CUDAInferencePipeline

    pipe = CUDAInferencePipeline.from_settings(device=device)
    return pipe.benchmark(warmup=warmup, iterations=iters)


def main() -> int:
    parser = argparse.ArgumentParser(description="VIS-OCCANY pipeline profiler")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--component", choices=["all", "voxelizer", "recon", "render", "e2e"], default="all"
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[ERROR] CUDA not available")
        return 1

    device = torch.device(args.device)
    print(f"[PROFILE] Device: {device} ({torch.cuda.get_device_name(device)})")
    print(f"[PROFILE] VRAM: {torch.cuda.get_device_properties(device).total_memory // 1024**2}MB")
    print()

    if args.component in ("all", "voxelizer"):
        print("=== Voxelizer Benchmark ===")
        r = profile_voxelizer(device)
        for k, v in r.items():
            print(f"  {k}: {v}")
        print()

    if args.component in ("all", "recon"):
        print("=== Reconstruction Stage ===")
        r = profile_reconstruction(device)
        for k, v in r.items():
            print(f"  {k}: {v}")
        print()

    if args.component in ("all", "render"):
        print("=== Rendering Stage ===")
        r = profile_rendering(device)
        for k, v in r.items():
            print(f"  {k}: {v}")
        print()

    if args.component in ("all", "e2e"):
        print("=== End-to-End Pipeline ===")
        r = profile_end_to_end(device)
        for k, v in r.items():
            print(f"  {k}: {v}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
