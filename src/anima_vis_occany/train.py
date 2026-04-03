"""Training entrypoint scaffold."""

from __future__ import annotations

import argparse

from anima_vis_occany.config import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VIS-OCCANY training scaffold")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--resume", default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    settings = load_settings()
    print(
        "VIS-OCCANY training scaffold ready",
        {
            "config": args.config,
            "max_steps": args.max_steps,
            "resume": args.resume,
            "package": settings.project.package_name,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
