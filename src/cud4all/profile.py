"""Measured performance profiles for adaptive computing."""

import json
import math

from dataclasses import dataclass
from pathlib import Path


OPERATIONS = ("add", "multiply", "chain", "matmul")
BACKENDS = ("cpu", "opencl")


@dataclass(frozen=True)
class Timing:

    upload_ms: float
    compute_ms: float
    download_ms: float
    total_ms: float

    @classmethod
    def from_dict(cls, data):

        if data.get("status") != "PASS":
            raise ValueError("Unvalidated benchmark measurement")

        values = {
            key: float(data[key])
            for key in (
                "upload_ms",
                "compute_ms",
                "download_ms",
                "total_ms",
            )
        }

        if any(
            not math.isfinite(value) or value < 0
            for value in values.values()
        ):
            raise ValueError("Invalid benchmark timing")

        if values["total_ms"] <= 0:
            raise ValueError("Total time must be positive")

        return cls(**values)


@dataclass(frozen=True)
class Measurement:

    operation: str
    size: int
    shape: tuple
    cpu: Timing
    opencl: Timing

    @property
    def speedup(self):
        return self.cpu.total_ms / self.opencl.total_ms

    @property
    def winner(self):
        return "opencl" if self.speedup > 1 else "cpu"


class PerformanceProfile:

    def __init__(self, report):

        if report.get("dtype") != "float32":
            raise ValueError("Only FP32 profiles are supported")

        self.platform = report["platform"]
        self.processor = report["processor"]
        self.python = report["python"]
        self.numpy = report["numpy"]
        self.cud4all = report["cud4all"]
        self.devices = dict(report["devices"])
        self.repeats = int(report["repeats"])

        if self.repeats < 1:
            raise ValueError("Invalid repeat count")

        self._measurements = {}

        for row in report["results"]:

            operation = row["operation"]
            size = int(row["size"])
            shape = tuple(row["shape"])

            if operation not in OPERATIONS:
                raise ValueError(
                    f"Unsupported operation: {operation}"
                )

            if size <= 0:
                raise ValueError("Invalid workload size")

            expected_shape = (
                (size, size)
                if operation == "matmul"
                else (size,)
            )

            if shape != expected_shape:
                raise ValueError("Unexpected workload shape")

            measurement = Measurement(
                operation=operation,
                size=size,
                shape=shape,
                cpu=Timing.from_dict(row["cpu"]),
                opencl=Timing.from_dict(row["opencl"]),
            )

            key = (operation, size)

            if key in self._measurements:
                raise ValueError("Duplicate benchmark measurement")

            self._measurements[key] = measurement

        if not self._measurements:
            raise ValueError("Empty performance profile")

    @classmethod
    def load(cls, path):

        path = Path(path)

        report = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        return cls(report)

    def measurements(self, operation):

        if operation not in OPERATIONS:
            raise ValueError(
                f"Unsupported operation: {operation}"
            )

        return tuple(sorted(
            (
                item
                for item in self._measurements.values()
                if item.operation == operation
            ),
            key=lambda item: item.size,
        ))

    def exact(self, operation, size):

        return self._measurements.get(
            (operation, size)
        )

    def bounds(self, operation, size):

        if size <= 0:
            raise ValueError("Size must be positive")

        lower = None
        upper = None

        for item in self.measurements(operation):

            if item.size <= size:
                lower = item

            if item.size >= size:
                upper = item
                break

        return lower, upper

    @property
    def count(self):
        return len(self._measurements)

    def __repr__(self):

        return (
            f"Cud4All.PerformanceProfile("
            f"measurements={self.count}, "
            f"repeats={self.repeats})"
        )