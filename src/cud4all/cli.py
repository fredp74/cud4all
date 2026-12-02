"""Cud4All command-line interface."""

import argparse
import json
import sys
from pathlib import Path

from .doctor import inventory


def positive_integer(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Expected a positive integer"
        )

    if number < 1:
        raise argparse.ArgumentTypeError(
            "Expected a positive integer"
        )

    return number


def calibration_repeats(value):
    number = positive_integer(value)

    if number < 2:
        raise argparse.ArgumentTypeError(
            "At least two repeats are required"
        )

    return number


def run_doctor(args):

    report = inventory()

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            "Cud4All Doctor - hardware inventory "
            "(no compute test)"
        )

        for key, value in report.items():
            print(f"{key}: {value}")

    return 0


def run_calibration(args):

    if args.output.exists():
        print(
            f"Error: output already exists: {args.output}",
            file=sys.stderr,
        )
        return 1

    try:
        from .calibration import (
            calibrate,
            save_calibration,
        )

        print("=" * 76)
        print("Cud4All - Local Calibration Engine")
        print("=" * 76)

        print(f"Repeats: {args.repeats}")
        print(f"Output: {args.output}")
        print()

        print(
            f"{'Operation':<12}"
            f"{'Size':>12}"
            f"{'CPU ms':>12}"
            f"{'GPU ms':>12}"
            f"{'Speedup':>11}"
            f"{'Winner':>10}"
        )

        def progress(row):

            print(
                f"{row['operation']:<12}"
                f"{row['size']:>12,}"
                f"{row['cpu']['total_ms']:>12.3f}"
                f"{row['opencl']['total_ms']:>12.3f}"
                f"{row['speedup']:>10.2f}x"
                f"{row['winner']:>10}",
                flush=True,
            )

        report = calibrate(
            repeats=args.repeats,
            progress=progress,
        )

        path = save_calibration(
            report,
            args.output,
        )

        print("\nCalibration summary")
        print("-" * 76)

        print("GPU:", report["selected_gpu"])
        print("Protocol:", report["calibration_protocol"])
        print("Fingerprint:", report["hardware_fingerprint"])
        print("Measurements:", len(report["results"]))
        print("Profile:", path)

        print("\nCud4All Calibration: SUCCESS")

        return 0

    except Exception as exc:

        print(
            f"Calibration failed: {exc}",
            file=sys.stderr,
        )

        return 1

    except KeyboardInterrupt:

        print(
            "\nCalibration interrupted",
            file=sys.stderr,
        )

        return 130



def run_plan(args):
    from dataclasses import asdict

    try:
        from .calibration import load_calibration
        from .planner import AdaptivePlanner

        profile = load_calibration(args.profile)

        planner = AdaptivePlanner(
            profile,
            minimum_speedup=args.minimum_speedup,
        )

        decision = planner.plan(
            args.operation,
            args.size,
        )

        if args.json:
            print(json.dumps(
                asdict(decision),
                indent=2,
                allow_nan=False,
            ))
        else:
            print("=" * 76)
            print("Cud4All - Adaptive Planner")
            print("=" * 76)

            print("Profile:", args.profile)
            print("Operation:", decision.operation)
            print(f"Size: {decision.size:,}")
            print("Backend:", decision.backend.upper())
            print("Source:", decision.source)
            print("Reason:", decision.reason)

            if decision.cpu_ms is not None:
                print(f"CPU: {decision.cpu_ms:.3f} ms")

            if decision.gpu_ms is not None:
                print(f"GPU: {decision.gpu_ms:.3f} ms")

            if decision.speedup is not None:
                print(f"Speedup: {decision.speedup:.2f}x")

            print()
            print("Planning only - no compute executed")

        return 0

    except Exception as exc:
        print(
            f"Planning failed: {exc}",
            file=sys.stderr,
        )
        return 1

    except KeyboardInterrupt:
        print(
            "Planning interrupted",
            file=sys.stderr,
        )
        return 130



def run_stable_plan(args):
    from dataclasses import asdict

    try:
        from .campaigns import load_campaigns
        from .stable_planner import StabilityAwarePlanner

        if not args.campaign_dir.is_dir():
            raise ValueError("Invalid campaign directory")

        paths = sorted(
            path
            for path in args.campaign_dir.glob("campaign-*.json")
            if path.is_file()
        )

        if len(paths) < 2:
            raise ValueError("At least two campaign files are required")

        measurements = load_campaigns(paths)

        planner = StabilityAwarePlanner(
            measurements,
            policy=args.policy,
            minimum_speedup=args.minimum_speedup,
        )

        decision = planner.plan(
            args.operation,
            args.size,
        )

        if args.json:
            print(json.dumps(
                asdict(decision),
                indent=2,
                allow_nan=False,
            ))
        else:
            print("=" * 76)
            print("Cud4All - Stability-Aware Planner")
            print("=" * 76)

            print("Campaign directory:", args.campaign_dir)
            print("Campaigns:", decision.campaign_count)
            print("Operation:", decision.operation)
            print(f"Size: {decision.size:,}")
            print("Policy:", decision.policy)
            print("Backend:", decision.backend.upper())
            print("Source:", decision.source)
            print("Reason:", decision.reason)
            print(f"Minimum margin: {args.minimum_speedup:.2f}x")

            cpu_label, gpu_label = {
                "performance": ("CPU median", "GPU median"),
                "balanced": ("CPU median", "GPU worst P95"),
                "latency": ("CPU worst P95", "GPU worst P95"),
            }[decision.policy]

            if decision.cpu_ms is not None:
                print(f"{cpu_label}: {decision.cpu_ms:.3f} ms")

            if decision.gpu_ms is not None:
                print(f"{gpu_label}: {decision.gpu_ms:.3f} ms")

            if decision.speedup is not None:
                print(f"Policy score: {decision.speedup:.2f}x")

            if decision.cpu_stability is not None:
                print("CPU stability:", decision.cpu_stability)
                print(f"CPU campaign CV: {decision.cpu_cv_percent:.3f}%")

            if decision.gpu_stability is not None:
                print("GPU stability:", decision.gpu_stability)
                print(f"GPU campaign CV: {decision.gpu_cv_percent:.3f}%")

            print()
            print("Planning only - no compute executed")

        return 0

    except Exception as exc:
        print(
            f"Stable planning failed: {exc}",
            file=sys.stderr,
        )
        return 1

    except KeyboardInterrupt:
        print(
            "Stable planning interrupted",
            file=sys.stderr,
        )
        return 130



def run_compare(args):
    from collections import Counter
    from dataclasses import asdict

    try:
        from .architecture import compare_architectures

        results = compare_architectures(
            args.reference,
            args.candidate,
        )

        if args.json:
            print(json.dumps(
                [asdict(row) for row in results],
                indent=2,
                allow_nan=False,
            ))
        else:
            print("=" * 100)
            print("Cud4All - Cross-Architecture Analytics")
            print("=" * 100)

            print("Reference:", results[0].reference_gpu)
            print("Candidate:", results[0].candidate_gpu)
            print("Reference bundle:", args.reference)
            print("Candidate bundle:", args.candidate)
            print()

            print(
                f"{'Operation':<12}"
                f"{'Size':>12}"
                f"{'Ref ms':>12}"
                f"{'Cand ms':>12}"
                f"{'Median':>10}"
                f"{'Ref P95':>12}"
                f"{'Cand P95':>12}"
                f"{'P95 ratio':>12}"
            )

            print("-" * 100)

            for row in results:
                print(
                    f"{row.operation:<12}"
                    f"{row.size:>12,}"
                    f"{row.reference_median_ms:>12.3f}"
                    f"{row.candidate_median_ms:>12.3f}"
                    f"{row.median_ratio:>9.2f}x"
                    f"{row.reference_p95_ms:>12.3f}"
                    f"{row.candidate_p95_ms:>12.3f}"
                    f"{row.p95_ratio:>11.2f}x"
                )

            median = Counter(
                row.median_winner for row in results
            )

            p95 = Counter(
                row.p95_winner for row in results
            )

            print()
            print("Workloads:", len(results))

            for label, counts in (
                ("Median", median),
                ("Worst P95", p95),
            ):
                print(f"{label} winners:")
                for key in ("reference", "candidate", "tie"):
                    print(f"  {key}: {counts[key]}")

            print()
            print("Ratios: reference time / candidate time")
            print("Above 1.0x favors the candidate")
            print("Offline analysis - no compute benchmark executed")
            print("Results compare complete system configurations")

        return 0

    except Exception as exc:
        print(
            f"Comparison failed: {exc}",
            file=sys.stderr,
        )
        return 1

    except KeyboardInterrupt:
        print(
            "Comparison interrupted",
            file=sys.stderr,
        )
        return 130


def main(argv=None):

    parser = argparse.ArgumentParser(
        prog="cud4all"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    doctor = sub.add_parser(
        "doctor",
        help="Read-only hardware inventory",
    )

    doctor.add_argument(
        "--json",
        action="store_true",
    )

    doctor.set_defaults(handler=run_doctor)

    calibration = sub.add_parser(
        "calibrate",
        help="Measure local CPU and OpenCL performance",
    )

    calibration.add_argument(
        "--repeats",
        type=calibration_repeats,
        default=15,
        help="Number of repetitions per workload (default: 15)",
    )

    calibration.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output calibration JSON file",
    )

    calibration.set_defaults(
        handler=run_calibration
    )


    plan = sub.add_parser(
        "plan",
        help="Recommend a backend using a local calibration",
    )

    plan.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="Local calibration JSON file",
    )

    plan.add_argument(
        "--operation",
        choices=["add", "multiply", "chain", "matmul"],
        required=True,
    )

    plan.add_argument(
        "--size",
        type=positive_integer,
        required=True,
        help="Vector length or square matrix dimension",
    )

    plan.add_argument(
        "--minimum-speedup",
        type=float,
        default=1.10,
        help="Minimum GPU speedup (default: 1.10)",
    )

    plan.add_argument(
        "--json",
        action="store_true",
        help="Output decision as JSON",
    )

    plan.set_defaults(handler=run_plan)


    stable = sub.add_parser(
        "plan-stable",
        help="Recommend a backend using multiple calibration campaigns",
    )

    stable.add_argument(
        "--campaign-dir",
        type=Path,
        required=True,
        help="Directory containing campaign-*.json files",
    )

    stable.add_argument(
        "--operation",
        choices=["add", "multiply", "chain", "matmul"],
        required=True,
    )

    stable.add_argument(
        "--size",
        type=positive_integer,
        required=True,
        help="Vector length or square matrix dimension",
    )

    stable.add_argument(
        "--policy",
        choices=["performance", "balanced", "latency"],
        default="balanced",
    )

    stable.add_argument(
        "--minimum-speedup",
        type=float,
        default=1.10,
        help="Minimum GPU policy score (default: 1.10)",
    )

    stable.add_argument(
        "--json",
        action="store_true",
        help="Output decision as JSON",
    )

    stable.set_defaults(handler=run_stable_plan)


    compare = sub.add_parser(
        "compare",
        help="Compare portable GPU campaign bundles offline",
    )

    compare.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference portable campaign JSON file",
    )

    compare.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="Candidate portable campaign JSON file",
    )

    compare.add_argument(
        "--json",
        action="store_true",
        help="Output comparisons as JSON",
    )

    compare.set_defaults(handler=run_compare)

    args = parser.parse_args(argv)

    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())