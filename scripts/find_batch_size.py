"""Auto-detect optimal batch size for VIS-OCCANY training on target GPU.

Usage:
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/find_batch_size.py --target 0.65
"""

from __future__ import annotations

import argparse
import gc
import sys

import torch


def get_gpu_memory(device: int = 0) -> tuple[int, int]:
    """Return (used_mb, total_mb) for a GPU."""
    props = torch.cuda.get_device_properties(device)
    total = props.total_memory // (1024 * 1024)
    used = torch.cuda.memory_allocated(device) // (1024 * 1024)
    return used, total


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def find_optimal_batch(
    target_util: float = 0.65,
    min_batch: int = 1,
    max_batch: int = 256,
    device: int = 0,
    input_height: int = 480,
    input_width: int = 640,
    seq_len: int = 6,
) -> int:
    """Binary search for optimal batch size targeting `target_util` VRAM usage."""
    from anima_vis_occany.model.reconstruction import ReconstructionStage

    dev = torch.device(f"cuda:{device}")
    _, total_mb = get_gpu_memory(device)
    target_mb = total_mb * target_util
    pct = target_util * 100
    print(f"[BATCH] GPU {device}: {total_mb}MB total, target {target_mb:.0f}MB ({pct:.0f}%)")

    model = ReconstructionStage().to(dev)
    model.eval()

    best_batch = min_batch
    lo, hi = min_batch, max_batch

    while lo <= hi:
        mid = (lo + hi) // 2
        cleanup()

        try:
            with torch.no_grad():
                frames = torch.randn(mid * seq_len, input_height, input_width, 3, device=dev)
                _ = model(frames)
                torch.cuda.synchronize()

            used, _ = get_gpu_memory(device)
            util = used / total_mb

            print(f"  batch={mid}: {used}MB / {total_mb}MB ({util * 100:.1f}%)")

            if util <= target_util + 0.05:
                best_batch = mid
                lo = mid + 1
            else:
                hi = mid - 1

            del frames
            cleanup()

        except torch.cuda.OutOfMemoryError:
            print(f"  batch={mid}: OOM")
            hi = mid - 1
            cleanup()

    del model
    cleanup()
    return best_batch


def main() -> int:
    parser = argparse.ArgumentParser(description="VIS-OCCANY batch size finder")
    parser.add_argument("--target", type=float, default=0.65, help="Target VRAM utilization")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--max-batch", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[ERROR] CUDA not available")
        return 1

    optimal = find_optimal_batch(
        target_util=args.target,
        device=args.device,
        input_height=args.height,
        input_width=args.width,
        seq_len=args.seq_len,
        max_batch=args.max_batch,
    )

    used, total = get_gpu_memory(args.device)
    print(f"\n[BATCH] Optimal batch_size={optimal} ({used}/{total}MB, {used / total * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
