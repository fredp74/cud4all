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
        type=positive_integer,
        default=5,
        help="Number of repetitions per workload (default: 5)",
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

    args = parser.parse_args(argv)

    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())