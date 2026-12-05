import os
import operator
from unittest.mock import patch

import numpy as np
import pytest

from cud4all import device
from cud4all.persistent import PersistentSession
from cud4all.memory import MemoryStats


OPERATIONS = [
    ("add", operator.add, 2),
    ("multiply", operator.mul, 1),
    ("matmul", operator.matmul, 2),
]


@pytest.fixture(params=["cpu", "opencl"])
def backend(request):
    if request.param == "opencl":
        if os.environ.get("CUD4ALL_TEST_OPENCL") != "1":
            pytest.skip("OpenCL tests disabled")

    return request.param


@pytest.mark.parametrize("operation, op, expected", OPERATIONS)
@pytest.mark.parametrize("limit", [None, 32, 48])
def test_direct_operation_rejected(backend, operation, op, expected, limit):
    with PersistentSession(
        backend, memory_limit_bytes=limit
    ) as session:
        a = session.upload(np.ones((2, 2)))
        b = session.upload(np.ones((2, 2)))

        before = session.memory_stats

        with patch.object(
            session._device._backend, operation
        ) as compute:
            with pytest.raises(RuntimeError, match="session.execute"):
                op(a, b)

            compute.assert_not_called()

        assert session.memory_stats == before


@pytest.mark.parametrize("operation, op, expected", OPERATIONS)
def test_classic_operations_preserved(backend, operation, op, expected):
    dev = device(backend)
    a = dev.array(np.ones((2, 2)))
    b = dev.array(np.ones((2, 2)))

    result = op(a, b)

    np.testing.assert_array_equal(
        result.numpy(), np.full((2, 2), expected)
    )


@pytest.mark.parametrize("operation, op, expected", OPERATIONS)
def test_session_operations_preserved(backend, operation, op, expected):
    with PersistentSession(
        backend, memory_limit_bytes=48
    ) as session:
        a = session.upload(np.ones((2, 2)))
        b = session.upload(np.ones((2, 2)))

        result = session.execute(operation, a, b)

        assert session.memory_stats == MemoryStats(3, 48, 48, 48)

        np.testing.assert_array_equal(
            result.numpy(), np.full((2, 2), expected)
        )


@pytest.mark.parametrize("operation, op, expected", OPERATIONS)
def test_managed_result_protected(backend, operation, op, expected):
    with PersistentSession(backend) as session:
        a = session.upload(np.ones((2, 2)))
        result = session.execute(operation, a, a)

        before = session.memory_stats

        with pytest.raises(RuntimeError, match="session.execute"):
            op(result, a)

        assert session.memory_stats == before


@pytest.mark.parametrize("operation, op, expected", OPERATIONS)
def test_mixed_operands_rejected(backend, operation, op, expected):
    with PersistentSession(backend) as session:
        managed = session.upload(np.ones((2, 2)))
        classic = session._device.array(np.ones((2, 2)))

        with patch.object(
            session._device._backend, operation
        ) as compute:
            with pytest.raises(RuntimeError, match="session.execute"):
                op(managed, classic)

            with pytest.raises(RuntimeError, match="session.execute"):
                op(classic, managed)

            compute.assert_not_called()


@pytest.mark.parametrize("operation, op, expected", OPERATIONS)
def test_closed_session_array_protected(backend, operation, op, expected):
    with PersistentSession(backend) as session:
        a = session.upload(np.ones((2, 2)))

    with patch.object(
        session._device._backend, operation
    ) as compute:
        with pytest.raises(RuntimeError, match="session.execute"):
            op(a, a)

        compute.assert_not_called()

    np.testing.assert_array_equal(
        a.numpy(), np.ones((2, 2))
    )
