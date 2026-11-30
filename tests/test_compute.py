"""Functional tests for the Cud4All compute engine."""

import os

import numpy as np
import pytest

import cud4all as ca


BACKENDS = ["cpu"]

if os.environ.get("CUD4ALL_TEST_OPENCL") == "1":
    BACKENDS.append("opencl")


@pytest.fixture(scope="module", params=BACKENDS)
def dev(request):
    return ca.device(request.param)


def test_device(dev):
    assert dev.backend in ("cpu", "opencl")
    assert dev.name


def test_array_metadata(dev):
    a = dev.array([[1, 2], [3, 4]])

    assert a.shape == (2, 2)
    assert a.ndim == 2
    assert a.size == 4
    assert a.nbytes == 16
    assert a.dtype == np.dtype(np.float32)


def test_roundtrip(dev):
    data = np.arange(100, dtype=np.float32)
    a = dev.array(data)

    np.testing.assert_array_equal(
        a.numpy(), data
    )


def test_addition(dev):
    a = dev.array([1, 2, 3])
    b = dev.array([4, 5, 6])

    np.testing.assert_array_equal(
        (a + b).numpy(), [5, 7, 9]
    )


def test_multiplication(dev):
    a = dev.array([1, 2, 3])
    b = dev.array([4, 5, 6])

    np.testing.assert_array_equal(
        (a * b).numpy(), [4, 10, 18]
    )


def test_chained_operations(dev):
    a = dev.array([1, 2, 3])
    b = dev.array([4, 5, 6])

    c = (a + b) * b

    np.testing.assert_array_equal(
        c.numpy(), [20, 35, 54]
    )


@pytest.mark.parametrize(
    "m,k,n",
    [
        (1, 1, 1),
        (16, 16, 16),
        (17, 19, 23),
        (32, 64, 16),
        (127, 193, 65),
        (256, 256, 256),
    ],
)
def test_matmul(dev, m, k, n):
    rng = np.random.default_rng(42)

    a = rng.uniform(
        -1, 1, size=(m, k)
    ).astype(np.float32)

    b = rng.uniform(
        -1, 1, size=(k, n)
    ).astype(np.float32)

    result = dev.array(a) @ dev.array(b)

    assert result.shape == (m, n)

    np.testing.assert_allclose(
        result.numpy(),
        a @ b,
        rtol=2e-5,
        atol=1e-4
    )


def test_invalid_elementwise_shape(dev):
    a = dev.array([1, 2, 3])
    b = dev.array([1, 2])

    with pytest.raises(ValueError):
        a + b


def test_invalid_matmul_shape(dev):
    a = dev.array(np.ones((2, 3)))
    b = dev.array(np.ones((4, 2)))

    with pytest.raises(ValueError):
        a @ b


def test_invalid_matmul_dimensions(dev):
    a = dev.array([1, 2, 3])

    with pytest.raises(ValueError):
        a @ a


def test_empty_array(dev):
    with pytest.raises(ValueError):
        dev.array([])


def test_scalar_array(dev):
    with pytest.raises(ValueError):
        dev.array(42)


def test_invalid_operand(dev):
    a = dev.array([1, 2, 3])

    with pytest.raises(TypeError):
        a + 1


def test_different_devices(dev):
    other = ca.device(dev.backend)

    a = dev.array([1, 2, 3])
    b = other.array([1, 2, 3])

    with pytest.raises(ValueError):
        a + b


def test_input_independence(dev):
    host = np.array([1, 2, 3], dtype=np.float32)

    a = dev.array(host)
    host[:] = 0

    np.testing.assert_array_equal(
        a.numpy(), [1, 2, 3]
    )


def test_download_independence(dev):
    a = dev.array([1, 2, 3])

    host = a.numpy()
    host[:] = 0

    np.testing.assert_array_equal(
        a.numpy(), [1, 2, 3]
    )


def test_synchronize(dev):
    a = dev.array([1, 2, 3])
    b = a + a

    dev.synchronize()

    np.testing.assert_array_equal(
        b.numpy(), [2, 4, 6]
    )


def test_unknown_backend():
    with pytest.raises(ValueError):
        ca.device("unknown")
