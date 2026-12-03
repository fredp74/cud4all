"""Adaptive execution using validated local campaigns."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from time import monotonic

import numpy as np

from .device import device
from .calibration import execute
from .campaigns import _analyze_campaigns
from .portable import _strict_json_loads
from pathlib import Path
from .hardware import (
    HardwareInfo,
    inspect_hardware,
    inspect_system,
    inspect_opencl,
)
from .selection import select_device, describe_device
from .stable_planner import (
    StabilityAwarePlanner,
    StabilityDecision,
)



def _recoverable_gpu_error(exc, *, preparing):
    """Identify recoverable GPU failures by execution phase."""

    if isinstance(exc, MemoryError):
        return True

    if preparing and isinstance(exc, (ImportError, RuntimeError)):
        return True

    try:
        import pyopencl as cl
    except ImportError:
        return False

    return isinstance(exc, cl.Error)


@dataclass(frozen=True)
class ExecutionResult:

    decision: StabilityDecision
    executed_backend: str
    device_name: str
    fallback_reason: str | None
    _data: np.ndarray

    def numpy(self):
        return self._data.copy()


class AdaptiveExecutionEngine:

    def __init__(
        self,
        campaign_paths,
        policy="balanced",
        minimum_speedup=1.10,
        *,
        system_check_interval=0.0,
    ):
        if (
            isinstance(system_check_interval, bool)
            or not isinstance(system_check_interval, Real)
            or not isfinite(system_check_interval)
            or system_check_interval < 0
        ):
            raise ValueError(
                "Invalid system check interval"
            )

        self._system_check_interval = float(
            system_check_interval
        )
        self._cached_system = None
        self._system_checked_at = None

        hardware = inspect_hardware()

        reports = [
            _strict_json_loads(
                Path(path).read_text(encoding="utf-8-sig")
            )
            for path in campaign_paths
        ]

        measurements = _analyze_campaigns(
            reports,
            lambda: hardware,
        )

        if inspect_hardware().fingerprint != hardware.fingerprint:
            raise RuntimeError(
                "Hardware changed during engine initialization"
            )

        self._hardware_fingerprint = hardware.fingerprint
        self._selected_gpu = select_device(hardware.devices)

        self._planner = StabilityAwarePlanner(
            measurements,
            policy=policy,
            minimum_speedup=minimum_speedup,
        )

        self._cpu = device("cpu")
        self._gpu = None

    def _invalidate_system_cache(self):
        self._cached_system = None
        self._system_checked_at = None

    def _inspect_execution_hardware(self):
        interval = getattr(
            self, "_system_check_interval", 0.0
        )

        if interval == 0.0:
            return inspect_hardware()

        now = monotonic()

        if (
            self._cached_system is None
            or self._system_checked_at is None
            or now - self._system_checked_at >= interval
        ):
            self._cached_system = inspect_system()
            self._system_checked_at = now

        devices, status = inspect_opencl()

        return HardwareInfo(
            system=self._cached_system,
            devices=devices,
            opencl_status=status,
        )

    @staticmethod
    def _prepare(operation, a, b):

        if operation not in (
            "add", "multiply", "chain", "matmul"
        ):
            raise ValueError("Unsupported operation")

        x = np.asarray(a, dtype=np.float32)
        y = np.asarray(b, dtype=np.float32)

        if x.shape != y.shape:
            raise ValueError("Input shapes must match")

        if x.size == 0:
            raise ValueError("Empty arrays are not supported")

        if x.size > 2**31 - 1:
            raise ValueError("Array exceeds supported size")

        if operation == "matmul":

            if x.ndim != 2 or x.shape[0] != x.shape[1]:
                raise ValueError("Square matrices required")

            size = int(x.shape[0])

        else:

            if x.ndim != 1:
                raise ValueError("One-dimensional vectors required")

            size = int(x.size)

        return (
            np.ascontiguousarray(x),
            np.ascontiguousarray(y),
            size,
        )

    @staticmethod
    def _run(dev, operation, x, y):

        a = dev.array(x)
        b = dev.array(y)

        result = execute(operation, a, b)

        dev.synchronize()

        host = result.numpy()

        dev.synchronize()

        return host

    def execute(self, operation, a, b):

        x, y, size = self._prepare(operation, a, b)

        decision = self._planner.plan(operation, size)

        fallback_reason = None

        if decision.backend == "opencl":

            preparing = True

            try:

                hardware = (
                    self._inspect_execution_hardware()
                )

                if hardware.fingerprint != self._hardware_fingerprint:
                    raise RuntimeError(
                        "Hardware fingerprint changed"
                    )

                if self._gpu is None:
                    self._gpu = device("opencl")

                if describe_device(
                    self._gpu._backend.device
                ) != self._selected_gpu:
                    raise RuntimeError(
                        "GPU identity differs from calibration"
                    )

                preparing = False

                host = self._run(
                    self._gpu, operation, x, y
                )

                return ExecutionResult(
                    decision=decision,
                    executed_backend="opencl",
                    device_name=self._gpu.name,
                    fallback_reason=None,
                    _data=host,
                )

            except Exception as exc:

                self._gpu = None
                self._invalidate_system_cache()

                if not _recoverable_gpu_error(exc, preparing=preparing):
                    raise

                fallback_reason = (
                    f"{type(exc).__name__}: {exc}"
                )

        host = self._run(
            self._cpu, operation, x, y
        )

        return ExecutionResult(
            decision=decision,
            executed_backend="cpu",
            device_name=self._cpu.name,
            fallback_reason=fallback_reason,
            _data=host,
        )