"""Reusable local performance calibration primitives."""

import statistics
import time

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

    metrics["max_abs_error"] = max_error
    metrics["status"] = "PASS"

    return metrics
