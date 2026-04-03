"""Inference CLI scaffold."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from anima_vis_occany.inference.pipeline import OccAnyInferencePipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VIS-OCCANY inference scaffold")
    parser.add_argument(
        "--input-npy", default=None, help="Optional path to frames stored as [N,H,W,3]."
    )
    parser.add_argument("--mode", choices=("sequence", "monocular", "surround"), default="sequence")
    parser.add_argument("--checkpoint-id", default="occany_must3r")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--prompt", action="append", default=[])
    return parser


def _load_frames(args: argparse.Namespace) -> torch.Tensor:
    if args.input_npy is not None:
        array = np.load(Path(args.input_npy))
        return torch.from_numpy(array).float()
    return torch.zeros((args.frames, args.height, args.width, 3), dtype=torch.float32)


def main() -> int:
    args = build_parser().parse_args()
    pipeline = OccAnyInferencePipeline.from_settings()
    frames = _load_frames(args)
    output = pipeline.run(
        frames=frames,
        mode=args.mode,
        semantic_prompts=tuple(args.prompt),
        checkpoint_id=args.checkpoint_id,
    )
    print(
        "VIS-OCCANY inference scaffold ready",
        {
            "mode": args.mode,
            "checkpoint_path": output.checkpoint_path,
            "occupancy_shape": tuple(output.occupancy.shape),
            "semantic_prompts": sorted(output.semantic_masks.keys()),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
