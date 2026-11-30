"""Adaptive workload planning based on measured performance."""

import math

from dataclasses import dataclass

from .profile import PerformanceProfile, OPERATIONS


@dataclass(frozen=True)
class Decision:

    operation: str
    size: int
    backend: str
    cpu_ms: float | None
    gpu_ms: float | None
    speedup: float | None
    source: str
    reason: str


class AdaptivePlanner:

    def __init__(
        self,
        profile,
        gpu_available=True,
        minimum_speedup=1.10,
    ):

        if not isinstance(profile, PerformanceProfile):
            raise TypeError("Expected a PerformanceProfile")

        if (
            not math.isfinite(minimum_speedup)
            or minimum_speedup < 1
        ):
            raise ValueError("Invalid minimum speedup")

        self.profile = profile
        self.gpu_available = bool(gpu_available)
        self.minimum_speedup = float(minimum_speedup)

    @staticmethod
    def _interpolate(size, lower, upper, backend):

        fraction = (
            (size - lower.size)
            / (upper.size - lower.size)
        )

        start = getattr(lower, backend).total_ms
        end = getattr(upper, backend).total_ms

        return start + fraction * (end - start)

    def plan(self, operation, size):

        if operation not in OPERATIONS:
            raise ValueError(
                f"Unsupported operation: {operation}"
            )

        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
        ):
            raise ValueError("Size must be a positive integer")

        if not self.gpu_available:

            return Decision(
                operation, size, "cpu",
                None, None, None,
                "fallback",
                "OpenCL backend unavailable",
            )

        exact = self.profile.exact(operation, size)

        if exact is not None:

            cpu_ms = exact.cpu.total_ms
            gpu_ms = exact.opencl.total_ms
            source = "measured"

        else:

            lower, upper = self.profile.bounds(
                operation, size
            )

            if lower is None or upper is None:

                return Decision(
                    operation, size, "cpu",
                    None, None, None,
                    "fallback",
                    "Workload outside calibrated range",
                )

            cpu_ms = self._interpolate(
                size, lower, upper, "cpu"
            )

            gpu_ms = self._interpolate(
                size, lower, upper, "opencl"
            )

            source = "interpolated"

        speedup = cpu_ms / gpu_ms

        if speedup >= self.minimum_speedup:

            backend = "opencl"
            reason = "GPU meets minimum speedup"

        elif speedup > 1:

            backend = "cpu"
            reason = "GPU advantage below decision margin"

        else:

            backend = "cpu"
            reason = "CPU has lower or equal estimated cost"

        return Decision(
            operation=operation,
            size=size,
            backend=backend,
            cpu_ms=cpu_ms,
            gpu_ms=gpu_ms,
            speedup=speedup,
            source=source,
            reason=reason,
        )

    def __repr__(self):

        return (
            "Cud4All.AdaptivePlanner("
            f"gpu_available={self.gpu_available}, "
            f"minimum_speedup={self.minimum_speedup})"
        )