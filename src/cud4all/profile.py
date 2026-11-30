"""Measured performance profiles for adaptive computing."""

import json
import math
import statistics

from dataclasses import asdict
from .stability import StabilityMetrics, analyze_samples

from dataclasses import dataclass
from pathlib import Path


OPERATIONS = ("add", "multiply", "chain", "matmul")
BACKENDS = ("cpu", "opencl")



def validate_v2_timing(data, repeats):
    keys = (
        "upload_ms",
        "compute_ms",
        "download_ms",
        "total_ms",
    )

    samples = data.get("samples_ms")

    if not isinstance(samples, dict):
        raise ValueError("Missing raw timing samples")

    if set(samples) != set(keys):
        raise ValueError("Unexpected timing sample fields")

    validated = {}

    for key in keys:
        values = samples[key]

        if not isinstance(values, list):
            raise ValueError("Invalid sample collection")

        if len(values) != repeats:
            raise ValueError("Sample count mismatch")

        for value in values:
            if type(value) not in (int, float):
                raise ValueError("Invalid timing sample")

            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid timing sample")

            if key == "total_ms" and value <= 0:
                raise ValueError("Total samples must be positive")

        if not math.isclose(
            float(data[key]),
            statistics.median(values),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("Timing median mismatch")

        validated[key] = tuple(values)

    for index in range(repeats):
        total = validated["total_ms"][index]

        parts = sum(
            validated[key][index]
            for key in keys
            if key != "total_ms"
        )

        if not math.isclose(
            total,
            parts,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("Timing components mismatch")

    calculated = analyze_samples(
        validated["total_ms"]
    )

    recorded = data.get("stability")
    expected = asdict(calculated)

    if not isinstance(recorded, dict):
        raise ValueError("Missing stability metrics")

    if set(recorded) != set(expected):
        raise ValueError("Unexpected stability fields")

    for key, value in expected.items():
        actual = recorded[key]

        if isinstance(value, str):
            valid = actual == value

        elif isinstance(value, int):
            valid = type(actual) is int and actual == value

        else:
            valid = (
                type(actual) in (int, float)
                and math.isfinite(actual)
                and math.isclose(
                    actual,
                    value,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
            )

        if not valid:
            raise ValueError(
                f"Stability metric mismatch: {key}"
            )

    return calculated


@dataclass(frozen=True)
class Timing:

    upload_ms: float
    compute_ms: float
    download_ms: float
    total_ms: float
    stability: StabilityMetrics | None = None

    @classmethod
    def from_dict(cls, data, repeats=None):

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

        if repeats is not None:
            values["stability"] = validate_v2_timing(
                data, repeats
            )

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

        self.schema_version = report.get(
            "calibration_schema_version"
        )

        self.protocol = report.get(
            "calibration_protocol"
        )

        version_pair = (
            self.schema_version,
            self.protocol,
        )

        if version_pair not in (
            (None, None),
            (1, "api-fp32-v1"),
            (2, "api-fp32-v2"),
        ):
            raise ValueError("Unsupported calibration protocol")

        if (
            self.schema_version is not None
            and type(self.schema_version) is not int
        ):
            raise ValueError("Invalid calibration schema")

        v2_repeats = None

        if self.schema_version == 2:
            if (
                type(report["repeats"]) is not int
                or self.repeats < 2
            ):
                raise ValueError("Invalid V2 repeat count")

            v2_repeats = self.repeats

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
                cpu=Timing.from_dict(row["cpu"], v2_repeats),
                opencl=Timing.from_dict(row["opencl"], v2_repeats),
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