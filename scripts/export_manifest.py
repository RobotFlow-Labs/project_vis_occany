#!/usr/bin/env python
"""Export a deployment manifest for VIS-OCCANY to JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export VIS-OCCANY deployment manifest to JSON.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="deployment_manifest.json",
        help="Output JSON file path (default: deployment_manifest.json)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        default=False,
        help="Pretty-print the JSON output",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from anima_vis_occany.production.manifest import build_manifest

    manifest = build_manifest()

    indent = 2 if args.pretty else None
    payload = manifest.model_dump(mode="json")
    json_str = json.dumps(payload, indent=indent)

    out_path = Path(args.output)
    out_path.write_text(json_str + "\n", encoding="utf-8")

    # -- summary -----------------------------------------------------------
    n_ckpt = len(manifest.checkpoints)
    n_bench = len(manifest.benchmark_targets)
    ckpt_status = all(c.exists for c in manifest.checkpoints)

    print(f"Module:      {manifest.module_name} ({manifest.codename})")
    print(f"Version:     {manifest.version}")
    print(f"Backend:     {manifest.backend}")
    print(f"Checkpoints: {n_ckpt} ({'all present' if ckpt_status else 'MISSING'})")
    print(f"Benchmarks:  {n_bench} targets")
    print(f"Written to:  {out_path.resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
