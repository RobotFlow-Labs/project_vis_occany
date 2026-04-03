#!/usr/bin/env python
"""Validate production readiness of VIS-OCCANY."""

from __future__ import annotations

import argparse
import sys
import time


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate VIS-OCCANY production readiness.",
    )
    parser.add_argument(
        "--checkpoint-id",
        type=str,
        default="occany_must3r",
        help="Checkpoint identifier to validate (default: occany_must3r)",
    )
    parser.add_argument(
        "--smoke-inference",
        action="store_true",
        default=False,
        help="Run a smoke inference with synthetic data",
    )
    parser.add_argument(
        "--latency-budget-ms",
        type=float,
        default=500.0,
        help="Maximum allowed inference latency in ms (default: 500.0)",
    )
    return parser.parse_args(argv)


def _run_smoke_inference(latency_budget_ms: float) -> tuple[bool, str]:
    """Create a tiny synthetic input, run the pipeline, and measure latency."""
    try:
        import torch

        from anima_vis_occany.inference.pipeline import InferencePipeline

        pipeline = InferencePipeline()

        # [2, 64, 96, 3] -- small synthetic RGB sequence
        dummy_input = torch.randint(0, 255, (2, 64, 96, 3), dtype=torch.uint8)

        t0 = time.perf_counter()
        _ = pipeline(dummy_input)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if elapsed_ms > latency_budget_ms:
            return False, (
                f"Inference latency {elapsed_ms:.1f}ms exceeds budget {latency_budget_ms:.1f}ms"
            )
        return True, f"Inference latency {elapsed_ms:.1f}ms (budget {latency_budget_ms:.1f}ms)"

    except Exception as exc:  # noqa: BLE001
        return False, f"Smoke inference failed: {exc}"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    from anima_vis_occany.production.health import HealthStatus, compute_health

    # -- health check ------------------------------------------------------
    report = compute_health()
    results: list[tuple[str, bool, str]] = []

    for check_name, passed in report.checks.items():
        detail = "OK" if passed else "FAILED"
        results.append((check_name, passed, detail))

    health_pass = report.status != HealthStatus.UNHEALTHY
    results.append(("health_status", health_pass, report.status.value))

    # -- smoke inference (optional) ----------------------------------------
    if args.smoke_inference:
        ok, msg = _run_smoke_inference(args.latency_budget_ms)
        results.append(("smoke_inference", ok, msg))

    # -- summary -----------------------------------------------------------
    print("=" * 60)
    print("VIS-OCCANY Production Validation")
    print("=" * 60)

    all_pass = True
    for name, passed, detail in results:
        tag = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{tag}] {name}: {detail}")

    if report.warnings:
        print()
        print("Warnings:")
        for w in report.warnings:
            print(f"  - {w}")

    print("=" * 60)
    verdict = "ALL CHECKS PASSED" if all_pass else "SOME CHECKS FAILED"
    print(f"Result: {verdict}")
    print("=" * 60)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
