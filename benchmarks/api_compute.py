"""Cud4All API performance benchmark."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import cud4all as ca

from cud4all.calibration import (
    VECTOR_SIZES,
    MATRIX_SIZES,
    execute,
    measure,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats", type=int, default=5
    )

    parser.add_argument(
        "--output", type=Path, default=None
    )

    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be positive")

    rng = np.random.default_rng(42)

    devices = {
        "cpu": ca.device("cpu"),
        "opencl": ca.device("opencl"),
    }

    report = {
        "benchmark": "Cud4All API Performance",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cud4all": ca.__version__,
        "repeats": args.repeats,
        "seed": 42,
        "dtype": "float32",
        "devices": {
            key: repr(dev)
            for key, dev in devices.items()
        },
        "results": [],
    }

    print("=" * 76)
    print("Cud4All - API Performance Benchmark")
    print("=" * 76)

    for name, dev in devices.items():
        print(f"{name}: {dev}")

    for operation in (
        "add", "multiply", "chain", "matmul"
    ):

        sizes = (
            MATRIX_SIZES
            if operation == "matmul"
            else VECTOR_SIZES
        )

        print(f"\nOperation: {operation.upper()}")
        print("-" * 76)

        print(
            f"{'Size':>10}"
            f"{'CPU ms':>13}"
            f"{'GPU ms':>13}"
            f"{'Speedup':>12}"
            f"{'Winner':>12}"
            f"{'Status':>10}"
        )

        for size in sizes:

            shape = (
                (size, size)
                if operation == "matmul"
                else (size,)
            )

            x = rng.random(shape, dtype=np.float32)
            y = rng.random(shape, dtype=np.float32)

            expected = execute(operation, x, y)

            cpu = measure(
                devices["cpu"],
                operation,
                x, y, expected,
                args.repeats,
            )

            gpu = measure(
                devices["opencl"],
                operation,
                x, y, expected,
                args.repeats,
            )

            speedup = (
                cpu["total_ms"] / gpu["total_ms"]
            )

            winner = (
                "GPU" if speedup > 1 else "CPU"
            )

            report["results"].append({
                "operation": operation,
                "size": size,
                "shape": list(shape),
                "cpu": cpu,
                "opencl": gpu,
                "speedup": speedup,
                "winner": winner,
            })

            print(
                f"{size:>10,}"
                f"{cpu['total_ms']:>13.3f}"
                f"{gpu['total_ms']:>13.3f}"
                f"{speedup:>11.2f}x"
                f"{winner:>12}"
                f"{'PASS':>10}"
            )

    if args.output is not None:

        args.output.parent.mkdir(
            parents=True, exist_ok=True
        )

        args.output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(f"\nJSON report: {args.output}")

    print("\nCud4All API Benchmark: SUCCESS")


if __name__ == "__main__":
    main()