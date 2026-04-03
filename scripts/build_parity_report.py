"""CLI: Build a parity report comparing eval results against paper targets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from anima_vis_occany.data.layout import ANIMA_TARGETS, PAPER_TARGETS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build parity report: actual vs paper/ANIMA targets.",
    )
    parser.add_argument(
        "--results-json",
        type=str,
        required=True,
        help="Path to evaluation results JSON (from eval scripts).",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="PARITY_REPORT.md",
        help="Output Markdown file (default: PARITY_REPORT.md).",
    )
    return parser.parse_args()


# Map from results-JSON fields to target keys.
_METRIC_MAP = {
    ("semantic_kitti", "sequence", "mean_iou"): "semantic_kitti_sequence_iou",
    ("semantic_kitti", "monocular", "mean_iou"): "semantic_kitti_monocular_iou",
    ("semantic_kitti", "sequence", "mean_miou"): "semantic_kitti_sequence_miou",
    ("semantic_kitti", "sequence", "mean_miousc"): "semantic_kitti_sequence_miousc",
    ("occ3d_nuscenes", "sequence", "mean_iou"): "occ3d_nuscenes_sequence_iou",
    ("occ3d_nuscenes", "surround", "mean_iou"): "occ3d_nuscenes_surround_iou",
    ("occ3d_nuscenes", "surround", "mean_miou"): "occ3d_nuscenes_surround_miou",
    ("occ3d_nuscenes", "surround", "mean_miousc"): "occ3d_nuscenes_surround_miousc",
}


def main() -> None:
    args = parse_args()
    results_path = Path(args.results_json)
    if not results_path.is_file():
        print(f"ERROR: results file not found: {results_path}", file=sys.stderr)
        sys.exit(1)

    results = json.loads(results_path.read_text())
    benchmark = results.get("benchmark", "unknown")
    mode = results.get("mode", "unknown")

    rows: list[tuple[str, str, float, float, float, str]] = []
    for metric_key in ("mean_iou", "mean_miou", "mean_miousc"):
        actual = results.get(metric_key)
        if actual is None:
            continue
        target_key = _METRIC_MAP.get((benchmark, mode, metric_key))
        if target_key is None:
            continue
        paper_val = PAPER_TARGETS.get(target_key, float("nan"))
        anima_val = ANIMA_TARGETS.get(target_key, float("nan"))
        passed = "PASS" if actual >= anima_val else "FAIL"
        rows.append((benchmark, metric_key, paper_val, anima_val, actual, passed))

    # Build Markdown
    lines: list[str] = [
        "# Parity Report",
        "",
        f"Benchmark: **{benchmark}** | Mode: **{mode}**",
        "",
        "| Benchmark | Metric | Paper Value | ANIMA Target | Actual | Pass/Fail |",
        "|-----------|--------|-------------|--------------|--------|-----------|",
    ]
    for bm, metric, paper, anima, actual, status in rows:
        lines.append(f"| {bm} | {metric} | {paper:.2f} | {anima:.2f} | {actual:.2f} | {status} |")
    lines.append("")

    total = len(rows)
    passed_count = sum(1 for *_, s in rows if s == "PASS")
    lines.append(f"**{passed_count}/{total} metrics pass ANIMA targets.**")
    lines.append("")

    md_text = "\n".join(lines)
    out_path = Path(args.output_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md_text)
    print(md_text)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
