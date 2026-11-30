"""Stability-aware workload planning."""

import math

from dataclasses import dataclass
from numbers import Real

from .campaigns import CampaignMetrics
from .profile import OPERATIONS, BACKENDS
from .stability import analyze_samples


POLICIES = ("performance", "balanced", "latency")


@dataclass(frozen=True)
class StabilityDecision:
    operation: str
    size: int
    backend: str
    policy: str
    cpu_ms: float | None
    gpu_ms: float | None
    speedup: float | None
    source: str
    reason: str
    campaign_count: int
    cpu_cv_percent: float | None
    gpu_cv_percent: float | None
    cpu_stability: str | None
    gpu_stability: str | None


class StabilityAwarePlanner:

    def __init__(
        self,
        measurements,
        policy="balanced",
        gpu_available=True,
        minimum_speedup=1.10,
    ):
        if policy not in POLICIES:
            raise ValueError("Unsupported planning policy")

        if (
            isinstance(minimum_speedup, bool)
            or not isinstance(minimum_speedup, Real)
            or not math.isfinite(minimum_speedup)
            or minimum_speedup < 1
        ):
            raise ValueError("Invalid minimum speedup")

        if type(gpu_available) is not bool:
            raise ValueError("Invalid GPU availability")

        self.policy = policy
        self.gpu_available = gpu_available
        self.minimum_speedup = float(minimum_speedup)

        self._measurements = {}
        self.campaign_count = None

        for row in measurements:

            self._validate(row)

            if self.campaign_count is None:
                self.campaign_count = row.campaign_count

            elif row.campaign_count != self.campaign_count:
                raise ValueError("Inconsistent campaign counts")

            key = (
                row.operation,
                row.size,
                row.backend,
            )

            if key in self._measurements:
                raise ValueError("Duplicate campaign measurement")

            self._measurements[key] = row

        if not self._measurements:
            raise ValueError("Empty campaign measurements")

        for operation, size, backend in self._measurements:

            for required in BACKENDS:

                if (
                    operation, size, required
                ) not in self._measurements:
                    raise ValueError("Missing backend measurement")

    @staticmethod
    def _validate(row):

        if not isinstance(row, CampaignMetrics):
            raise TypeError("Expected CampaignMetrics")

        if row.operation not in OPERATIONS:
            raise ValueError("Unsupported operation")

        if row.backend not in BACKENDS:
            raise ValueError("Unsupported backend")

        if type(row.size) is not int or row.size <= 0:
            raise ValueError("Invalid workload size")

        if (
            type(row.campaign_count) is not int
            or row.campaign_count < 2
            or not isinstance(row.campaign_medians, tuple)
            or len(row.campaign_medians) != row.campaign_count
        ):
            raise ValueError("Invalid campaign count")

        expected = analyze_samples(row.campaign_medians)

        if row.dispersion != expected:
            raise ValueError("Inconsistent campaign statistics")

        for value in (
            row.worst_p95_ms,
            row.maximum_internal_cv_percent,
            row.worst_best_ratio,
            row.drift_percent,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError("Invalid campaign metric")

        if row.worst_p95_ms < expected.maximum:
            raise ValueError("Invalid worst P95")

        if row.maximum_internal_cv_percent < 0:
            raise ValueError("Invalid internal CV")

        if not math.isclose(
            row.worst_best_ratio,
            expected.maximum / expected.minimum,
            rel_tol=1e-9,
        ):
            raise ValueError("Invalid worst/best ratio")

        drift = (
            row.campaign_medians[-1]
            / row.campaign_medians[0] - 1
        ) * 100

        if not math.isclose(
            row.drift_percent,
            drift,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("Invalid campaign drift")

    def _fallback(self, operation, size, reason):

        return StabilityDecision(
            operation=operation,
            size=size,
            backend="cpu",
            policy=self.policy,
            cpu_ms=None,
            gpu_ms=None,
            speedup=None,
            source="fallback",
            reason=reason,
            campaign_count=self.campaign_count,
            cpu_cv_percent=None,
            gpu_cv_percent=None,
            cpu_stability=None,
            gpu_stability=None,
        )

    def plan(self, operation, size):

        if operation not in OPERATIONS:
            raise ValueError("Unsupported operation")

        if type(size) is not int or size <= 0:
            raise ValueError("Size must be a positive integer")

        if not self.gpu_available:
            return self._fallback(
                operation,
                size,
                "OpenCL backend unavailable",
            )

        cpu = self._measurements.get(
            (operation, size, "cpu")
        )

        gpu = self._measurements.get(
            (operation, size, "opencl")
        )

        if cpu is None or gpu is None:
            return self._fallback(
                operation,
                size,
                "No exact campaign measurement",
            )

        if self.policy == "performance":

            cpu_ms = cpu.dispersion.median
            gpu_ms = gpu.dispersion.median

        elif self.policy == "balanced":

            cpu_ms = cpu.dispersion.median
            gpu_ms = gpu.worst_p95_ms

        else:

            cpu_ms = cpu.worst_p95_ms
            gpu_ms = gpu.worst_p95_ms

        speedup = cpu_ms / gpu_ms

        if not math.isfinite(speedup):
            raise ValueError("Invalid decision score")

        if speedup >= self.minimum_speedup:

            backend = "opencl"
            reason = "GPU meets policy decision margin"

        elif speedup > 1:

            backend = "cpu"
            reason = "GPU advantage below decision margin"

        else:

            backend = "cpu"
            reason = "CPU has lower or equal policy cost"

        return StabilityDecision(
            operation=operation,
            size=size,
            backend=backend,
            policy=self.policy,
            cpu_ms=cpu_ms,
            gpu_ms=gpu_ms,
            speedup=speedup,
            source="campaigns",
            reason=reason,
            campaign_count=self.campaign_count,
            cpu_cv_percent=cpu.dispersion.cv_percent,
            gpu_cv_percent=gpu.dispersion.cv_percent,
            cpu_stability=cpu.dispersion.classification,
            gpu_stability=gpu.dispersion.classification,
        )

    def __repr__(self):

        return (
            "Cud4All.StabilityAwarePlanner("
            f"policy={self.policy!r}, "
            f"campaigns={self.campaign_count}, "
            f"gpu_available={self.gpu_available}, "
            f"minimum_speedup={self.minimum_speedup})"
        )