"""Cud4All Compute Engine smoke test."""

import numpy as np
import cud4all as ca

print("=" * 60)
print("Cud4All - Ignition Compute Engine Alpha")
print("=" * 60)

rng = np.random.default_rng(42)

for backend in ("cpu", "opencl"):

    dev = ca.device(backend)

    print(f"\nDevice: {dev}")

    a = dev.array([1, 2, 3, 4])
    b = dev.array([5, 6, 7, 8])

    print(f"Array: {a}")

    c = a + b
    d = a * b
    e = (a + b) * b

    np.testing.assert_array_equal(
        c.numpy(), [6, 8, 10, 12]
    )

    np.testing.assert_array_equal(
        d.numpy(), [5, 12, 21, 32]
    )

    np.testing.assert_array_equal(
        e.numpy(), [30, 48, 70, 96]
    )

    print("Addition: PASS")
    print("Multiplication: PASS")
    print("Chained operations: PASS")

    x = rng.random((127, 193), dtype=np.float32)
    y = rng.random((193, 65), dtype=np.float32)

    gx = dev.array(x)
    gy = dev.array(y)

    gz = gx @ gy

    result = gz.numpy()
    expected = x @ y

    np.testing.assert_allclose(
        result, expected,
        rtol=2e-5, atol=1e-4
    )

    print(f"Matrix result: {gz}")
    print(
        "Maximum error:",
        np.max(np.abs(result - expected))
    )
    print("Rectangular GEMM: PASS")

    try:
        a + dev.array([1, 2])
    except ValueError:
        print("Shape validation: PASS")
    else:
        raise AssertionError("Invalid shape accepted")

    dev.synchronize()

print("\nCud4All Compute Engine: SUCCESS")
