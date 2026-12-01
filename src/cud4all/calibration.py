"""Reusable local performance calibration primitives."""

import statistics
import time
from dataclasses import asdict

from .stability import analyze_samples
from .selection import (
    select_device,
    describe_device,
    canonical_inventory,
)

import numpy as np


VECTOR_SIZES = [
    1_000,
    10_000,
    100_000,
    1_000_000,
    5_000_000,
    10_000_000,
]


MATRIX_SIZES = [
    64, 128, 256, 512, 1024, 2048
]


def execute(operation, a, b):

    if operation == "add":
        return a + b

    if operation == "multiply":
        return a * b

    if operation == "chain":
        result = a

        for _ in range(10):
            result = (result + b) * b

        return result

    if operation == "matmul":
        return a @ b

    raise ValueError(operation)


def measure(dev, operation, x, y, expected, repeats):

    samples = {
        "upload_ms": [],
        "compute_ms": [],
        "download_ms": [],
        "total_ms": [],
    }

    max_error = 0.0

    # Warm-up
    a = dev.array(x)
    b = dev.array(y)
    c = execute(operation, a, b)
    dev.synchronize()
    c.numpy()
    del a, b, c

    for _ in range(repeats):

        dev.synchronize()
        t0 = time.perf_counter()

        a = dev.array(x)
        b = dev.array(y)
        dev.synchronize()

        t1 = time.perf_counter()

        c = execute(operation, a, b)
        dev.synchronize()

        t2 = time.perf_counter()

        result = c.numpy()
        dev.synchronize()

        t3 = time.perf_counter()

        np.testing.assert_allclose(
            result,
            expected,
            rtol=2e-5,
            atol=1e-4,
        )

        error = float(
            np.max(np.abs(result - expected))
        )

        max_error = max(max_error, error)

        samples["upload_ms"].append(
            (t1 - t0) * 1000
        )

        samples["compute_ms"].append(
            (t2 - t1) * 1000
        )

        samples["download_ms"].append(
            (t3 - t2) * 1000
        )

        samples["total_ms"].append(
            (t3 - t0) * 1000
        )

        del a, b, c, result

    metrics = {
        key: statistics.median(values)
        for key, values in samples.items()
    }

    metrics["samples_ms"] = samples

    metrics["stability"] = (
        asdict(analyze_samples(samples["total_ms"]))
        if repeats >= 2 else None
    )

    metrics["max_abs_error"] = max_error
    metrics["status"] = "PASS"

    return metrics



CALIBRATION_SCHEMA_VERSION = 2
CALIBRATION_PROTOCOL = "api-fp32-v2"

SUPPORTED_PROTOCOLS = (
    (1, "api-fp32-v1"),
    (2, "api-fp32-v2"),
)


def calibrate(repeats=15, progress=None):
    """Measure local CPU and OpenCL performance."""

    from datetime import datetime, timezone

    import cud4all as ca

    from .hardware import inspect_hardware
    from .profile import PerformanceProfile, OPERATIONS

    if (
        isinstance(repeats, bool)
        or not isinstance(repeats, int)
        or repeats < 2
    ):
        raise ValueError("At least two repeats are required")

    hardware = inspect_hardware()

    if hardware.opencl_status != "available":
        raise RuntimeError(
            "Complete OpenCL inspection required"
        )

    gpu = select_device(hardware.devices)

    devices = {
        "cpu": ca.device("cpu"),
        "opencl": ca.device("opencl"),
    }

    selected = devices["opencl"]._backend.device

    if (
        selected.name != gpu.name
        or int(selected.vendor_id) != gpu.vendor_id
        or selected.driver_version != gpu.driver_version
        or selected.platform.name != gpu.platform_name
    ):
        raise RuntimeError(
            "Selected GPU differs from inspected GPU"
        )

    if describe_device(selected) != gpu:
        raise RuntimeError(
            "Selected GPU metadata differs from inspection"
        )

    rng = np.random.default_rng(42)

    report = {
        "benchmark": "Cud4All API Performance",
        "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
        "calibration_protocol": CALIBRATION_PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hardware_fingerprint": hardware.fingerprint,
        "hardware": hardware.to_dict(),
        "selected_gpu": gpu.name,
        "selected_gpu_identity": asdict(gpu),
        "platform": hardware.system.operating_system,
        "processor": hardware.system.processor,
        "python": hardware.system.python,
        "numpy": np.__version__,
        "cud4all": ca.__version__,
        "repeats": repeats,
        "seed": 42,
        "dtype": "float32",
        "devices": {
            key: repr(dev)
            for key, dev in devices.items()
        },
        "results": [],
    }

    for operation in OPERATIONS:

        sizes = (
            MATRIX_SIZES
            if operation == "matmul"
            else VECTOR_SIZES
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
                repeats,
            )

            opencl = measure(
                devices["opencl"],
                operation,
                x, y, expected,
                repeats,
            )

            speedup = (
                cpu["total_ms"] / opencl["total_ms"]
            )

            row = {
                "operation": operation,
                "size": size,
                "shape": list(shape),
                "cpu": cpu,
                "opencl": opencl,
                "speedup": speedup,
                "winner": (
                    "GPU" if speedup > 1 else "CPU"
                ),
            }

            report["results"].append(row)

            if progress is not None:
                progress(row)

            del x, y, expected

    final_hardware = inspect_hardware()

    if final_hardware.fingerprint != hardware.fingerprint:
        raise RuntimeError(
            "Hardware fingerprint changed during calibration"
        )

    profile = PerformanceProfile(report)

    if profile.count != 24:
        raise RuntimeError("Incomplete calibration")

    return report


def is_compatible(report, hardware=None):
    """Check calibration metadata against local hardware."""

    from .hardware import inspect_hardware

    version = report.get("calibration_schema_version")
    protocol = report.get("calibration_protocol")

    if type(version) is not int:
        return False

    if (version, protocol) not in SUPPORTED_PROTOCOLS:
        return False

    if hardware is None:
        hardware = inspect_hardware()

    if hardware.opencl_status != "available":
        return False

    try:
        gpu = select_device(hardware.devices)

        if (
            report.get("hardware_fingerprint")
            != hardware.fingerprint
        ):
            return False

        if canonical_inventory(
            report["hardware"]
        ) != canonical_inventory(hardware.to_dict()):
            return False

        if report.get("selected_gpu") != gpu.name:
            return False

        if "selected_gpu_identity" not in report:
            return len(hardware.devices) == 1

        return report["selected_gpu_identity"] == asdict(gpu)

    except (RuntimeError, KeyError, TypeError, ValueError):
        return False


def save_calibration(report, path):
    """Save a validated calibration without overwriting files."""

    import json
    from pathlib import Path

    from .profile import PerformanceProfile

    profile = PerformanceProfile(report)

    _validate_workloads(profile)

    if not is_compatible(report):
        raise ValueError("Incompatible calibration")

    payload = json.dumps(
        report,
        indent=2,
        allow_nan=False,
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")

    return path


def load_calibration(path):
    """Load a compatible local performance profile."""

    import json
    from pathlib import Path

    from .profile import PerformanceProfile

    report = json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

    if not is_compatible(report):
        raise ValueError("Incompatible calibration")

    profile = PerformanceProfile(report)

    _validate_workloads(profile)

    return profile


def _validate_workloads(profile):
    """Validate the complete calibration workload set."""

    expected = {
        (operation, size)
        for operation in ("add", "multiply", "chain", "matmul")
        for size in (
            MATRIX_SIZES
            if operation == "matmul"
            else VECTOR_SIZES
        )
    }

    actual = {
        (operation, row.size)
        for operation in ("add", "multiply", "chain", "matmul")
        for row in profile.measurements(operation)
    }

    if actual != expected:
        raise ValueError("Incomplete calibration")
