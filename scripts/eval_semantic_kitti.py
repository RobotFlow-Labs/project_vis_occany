"""CLI: Evaluate OccAny predictions against SemanticKITTI ground truth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from anima_vis_occany.eval.semantic_kitti import SemanticKITTIBenchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OccAny SemanticKITTI predictions.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=str,
        required=True,
        help="Directory with prediction .pt files ({frame_id:06d}.pt).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="/mnt/forge-data/datasets/kitti",
        help="Root of SemanticKITTI dataset.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save results as JSON.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["sequence", "monocular"],
        default="sequence",
        help="Evaluation mode (sequence or monocular).",
    )
    parser.add_argument(
        "--sequence-id",
        type=int,
        default=8,
        help="SemanticKITTI sequence ID for GT lookup (default: 8 = val).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_dir = Path(args.predictions_dir)
    if not pred_dir.is_dir():
        print(f"ERROR: predictions dir not found: {pred_dir}", file=sys.stderr)
        sys.exit(1)

    pred_files = sorted(pred_dir.glob("*.pt"))
    if not pred_files:
        print(f"ERROR: no .pt files found in {pred_dir}", file=sys.stderr)
        sys.exit(1)

    bench = SemanticKITTIBenchmark()
    print(f"[EVAL] SemanticKITTI | mode={args.mode} | seq={args.sequence_id}")
    print(f"[EVAL] Predictions: {pred_dir} ({len(pred_files)} files)")
    print(f"[EVAL] Data root:   {args.data_root}")
    print()

    all_metrics: list[dict] = []
    for pf in pred_files:
        frame_id = int(pf.stem)
        pred = torch.load(pf, map_location="cpu", weights_only=True)
        gt = bench.load_ground_truth(args.sequence_id, frame_id, args.data_root)
        metrics = bench.evaluate_sample(pred_occupancy=pred, gt_tensor=gt)
        all_metrics.append(metrics)

        iou = metrics["iou"]
        miou = metrics["miou"]
        miousc = metrics["miousc"]
        print(f"  frame {frame_id:06d}  IoU={iou:.4f}  mIoU={miou:.4f}  mIoU_sc={miousc:.4f}")

    # Aggregate
    n = len(all_metrics)
    avg_iou = sum(m["iou"] for m in all_metrics) / n
    avg_miou = sum(m["miou"] for m in all_metrics) / n
    avg_miousc = sum(m["miousc"] for m in all_metrics) / n

    print()
    print("=" * 60)
    print(f"  MEAN  IoU={avg_iou:.4f}  mIoU={avg_miou:.4f}  mIoU_sc={avg_miousc:.4f}")
    print(f"  Evaluated {n} frames")
    print("=" * 60)

    results = {
        "benchmark": "semantic_kitti",
        "mode": args.mode,
        "sequence_id": args.sequence_id,
        "num_frames": n,
        "mean_iou": round(avg_iou * 100, 2),
        "mean_miou": round(avg_miou * 100, 2),
        "mean_miousc": round(avg_miousc * 100, 2),
    }

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
