"""Tests for logical memory budgets."""

import pytest

from cud4all.budget import MemoryBudget, MemoryBudgetExceeded


def test_unlimited_budget():
    budget = MemoryBudget()

    assert budget.limit_bytes is None
    assert budget.available_bytes(1000) is None
    assert budget.check(1000, 1000000000) is None


def test_finite_budget():
    budget = MemoryBudget(1024)

    assert budget.limit_bytes == 1024
    assert budget.available_bytes(640) == 384


def test_allocation_below_limit():
    budget = MemoryBudget(1024)

    assert budget.check(640, 128) is None


def test_allocation_exact_limit():
    budget = MemoryBudget(1024)

    assert budget.check(640, 384) is None


def test_allocation_above_limit():
    budget = MemoryBudget(1024)

    with pytest.raises(MemoryBudgetExceeded):
        budget.check(640, 385)


def test_exception_details():
    budget = MemoryBudget(1024)

    with pytest.raises(MemoryBudgetExceeded) as captured:
        budget.check(640, 512)

    error = captured.value

    assert isinstance(error, MemoryError)
    assert error.limit_bytes == 1024
    assert error.live_bytes == 640
    assert error.requested_bytes == 512
    assert error.available_bytes == 384

    assert "requested=512 bytes" in str(error)
    assert "available=384 bytes" in str(error)


def test_zero_budget():
    budget = MemoryBudget(0)

    assert budget.available_bytes(0) == 0
    assert budget.check(0, 0) is None

    with pytest.raises(MemoryBudgetExceeded):
        budget.check(0, 4)


def test_exhausted_budget():
    budget = MemoryBudget(1024)

    assert budget.available_bytes(1024) == 0

    with pytest.raises(MemoryBudgetExceeded):
        budget.check(1024, 1)


def test_already_exceeded_budget():
    budget = MemoryBudget(1024)

    assert budget.available_bytes(2048) == 0

    with pytest.raises(MemoryBudgetExceeded):
        budget.check(2048, 0)


def test_zero_request():
    budget = MemoryBudget(1024)

    assert budget.check(1024, 0) is None


def test_large_integer_budget():
    limit = 2**64
    budget = MemoryBudget(limit)

    assert budget.check(limit - 4, 4) is None

    with pytest.raises(MemoryBudgetExceeded):
        budget.check(limit - 4, 5)


@pytest.mark.parametrize("value", [True, False, 1.5, "1024", []])
def test_invalid_limit_type(value):
    with pytest.raises(TypeError):
        MemoryBudget(value)


@pytest.mark.parametrize("value", [-1, -1024])
def test_negative_limit(value):
    with pytest.raises(ValueError):
        MemoryBudget(value)


@pytest.mark.parametrize("value", [None, True, 1.5, "4"])
def test_invalid_live_bytes(value):
    budget = MemoryBudget(1024)

    with pytest.raises(TypeError):
        budget.available_bytes(value)

    with pytest.raises(TypeError):
        budget.check(value, 4)


@pytest.mark.parametrize("value", [None, False, 1.5, "4"])
def test_invalid_requested_bytes(value):
    budget = MemoryBudget(1024)

    with pytest.raises(TypeError):
        budget.check(0, value)


def test_negative_live_bytes():
    budget = MemoryBudget(1024)

    with pytest.raises(ValueError):
        budget.available_bytes(-1)

    with pytest.raises(ValueError):
        budget.check(-1, 4)


def test_negative_requested_bytes():
    budget = MemoryBudget(1024)

    with pytest.raises(ValueError):
        budget.check(0, -4)


def test_unlimited_budget_validates_inputs():
    budget = MemoryBudget()

    with pytest.raises(ValueError):
        budget.check(0, -1)

    with pytest.raises(TypeError):
        budget.check(True, 4)


def test_rejected_request_does_not_change_budget():
    budget = MemoryBudget(1024)

    with pytest.raises(MemoryBudgetExceeded):
        budget.check(640, 512)

    assert budget.limit_bytes == 1024
    assert budget.available_bytes(640) == 384
    assert budget.check(640, 384) is None


import gc
from unittest.mock import patch

import numpy as np

from cud4all.persistent import PersistentSession
from cud4all.memory import MemoryStats


def test_session_unlimited_budget():
    with PersistentSession("cpu") as session:
        assert session.memory_limit_bytes is None
        assert session.memory_available_bytes is None

        a = session.upload(np.zeros(100))

        assert a.nbytes == 400
        assert session.memory_available_bytes is None


def test_session_initial_budget():
    with PersistentSession("cpu", memory_limit_bytes=1024) as session:
        assert session.memory_limit_bytes == 1024
        assert session.memory_available_bytes == 1024


def test_session_upload_below_budget():
    with PersistentSession("cpu", memory_limit_bytes=1024) as session:
        a = session.upload(np.zeros(100))

        assert a.nbytes == 400
        assert session.memory_available_bytes == 624


def test_session_upload_exact_budget():
    with PersistentSession("cpu", memory_limit_bytes=400) as session:
        a = session.upload(np.zeros(100))

        assert a.nbytes == 400
        assert session.memory_available_bytes == 0


def test_session_upload_above_budget():
    with PersistentSession("cpu", memory_limit_bytes=399) as session:
        with patch.object(session._device._backend, "upload") as upload:
            with pytest.raises(MemoryBudgetExceeded):
                session.upload(np.zeros(100))

            upload.assert_not_called()

        assert session.memory_stats == MemoryStats(0, 0, 0, 0)


def test_session_cumulative_upload_budget():
    with PersistentSession("cpu", memory_limit_bytes=800) as session:
        a = session.upload(np.zeros(100))
        b = session.upload(np.zeros(100))

        assert session.memory_available_bytes == 0

        with pytest.raises(MemoryBudgetExceeded):
            session.upload([1.0])

        assert session.memory_stats == MemoryStats(2, 800, 800, 800)


def test_session_budget_recovery():
    with PersistentSession("cpu", memory_limit_bytes=400) as session:
        a = session.upload(np.zeros(100))

        del a
        gc.collect()

        assert session.memory_available_bytes == 400

        b = session.upload(np.zeros(100))

        assert session.memory_stats == MemoryStats(1, 400, 400, 800)


def test_session_zero_budget():
    with PersistentSession("cpu", memory_limit_bytes=0) as session:
        with pytest.raises(MemoryBudgetExceeded):
            session.upload([1.0])

        assert session.memory_stats == MemoryStats(0, 0, 0, 0)


@pytest.mark.parametrize("data", [1.0, [], np.empty((0, 2))])
def test_session_budget_invalid_input(data):
    with PersistentSession("cpu", memory_limit_bytes=0) as session:
        with pytest.raises(ValueError):
            session.upload(data)

        assert session.memory_stats == MemoryStats(0, 0, 0, 0)


def test_session_budget_uses_fp32_size():
    with PersistentSession("cpu", memory_limit_bytes=400) as session:
        data = np.zeros(100, dtype=np.float64)
        a = session.upload(data)

        assert data.nbytes == 800
        assert a.nbytes == 400
        assert session.memory_available_bytes == 0


def test_session_failed_backend_upload():
    with PersistentSession("cpu", memory_limit_bytes=400) as session:
        with patch.object(
            session._device._backend,
            "upload",
            side_effect=MemoryError("Simulated allocation failure"),
        ):
            with pytest.raises(MemoryError):
                session.upload(np.zeros(100))

        assert session.memory_available_bytes == 400
        assert session.memory_stats == MemoryStats(0, 0, 0, 0)


@pytest.mark.parametrize("operation", ["add", "multiply", "matmul"])
def test_compute_exact_budget(operation):
    with PersistentSession("cpu", memory_limit_bytes=1200) as session:
        a = session.upload(np.ones((10, 10)))
        b = session.upload(np.ones((10, 10)))

        result = session.execute(operation, a, b)

        assert result.nbytes == 400
        assert session.memory_available_bytes == 0
        assert session.memory_stats == MemoryStats(3, 1200, 1200, 1200)

        expected = 10 if operation == "matmul" else (
            2 if operation == "add" else 1
        )

        np.testing.assert_array_equal(
            result.numpy(),
            np.full((10, 10), expected),
        )


@pytest.mark.parametrize("operation", ["add", "multiply", "matmul"])
def test_compute_budget_rejection(operation):
    with PersistentSession("cpu", memory_limit_bytes=1199) as session:
        a = session.upload(np.ones((10, 10)))
        b = session.upload(np.ones((10, 10)))

        before = session.memory_stats

        with patch.object(session._device._backend, operation) as compute:
            with pytest.raises(MemoryBudgetExceeded) as captured:
                session.execute(operation, a, b)

            compute.assert_not_called()

        assert captured.value.requested_bytes == 400
        assert captured.value.available_bytes == 399
        assert session.memory_stats == before


def test_compute_rectangular_exact_budget():
    with PersistentSession("cpu", memory_limit_bytes=14336) as session:
        a = session.upload(np.ones((32, 64)))
        b = session.upload(np.ones((64, 16)))

        result = session.execute("matmul", a, b)

        assert result.shape == (32, 16)
        assert result.nbytes == 2048
        assert session.memory_available_bytes == 0
        assert session.memory_stats == MemoryStats(
            3, 14336, 14336, 14336
        )

        np.testing.assert_array_equal(
            result.numpy(), np.full((32, 16), 64)
        )


def test_compute_rectangular_budget_rejection():
    with PersistentSession("cpu", memory_limit_bytes=14335) as session:
        a = session.upload(np.ones((32, 64)))
        b = session.upload(np.ones((64, 16)))

        with patch.object(session._device._backend, "matmul") as compute:
            with pytest.raises(MemoryBudgetExceeded) as captured:
                session.execute("matmul", a, b)

            compute.assert_not_called()

        assert captured.value.requested_bytes == 2048
        assert captured.value.available_bytes == 2047
        assert session.memory_stats == MemoryStats(
            2, 12288, 12288, 12288
        )


def test_compute_budget_recovery():
    with PersistentSession("cpu", memory_limit_bytes=1200) as session:
        a = session.upload(np.ones(100))
        b = session.upload(np.ones(100))

        result = session.execute("add", a, b)

        with pytest.raises(MemoryBudgetExceeded):
            session.execute("multiply", a, b)

        del result
        gc.collect()

        assert session.memory_available_bytes == 400

        result = session.execute("multiply", a, b)

        assert session.memory_stats == MemoryStats(
            3, 1200, 1200, 1600
        )


@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_compute_invalid_elementwise_shapes(operation):
    with PersistentSession("cpu", memory_limit_bytes=120) as session:
        a = session.upload(np.ones(10))
        b = session.upload(np.ones(20))

        with pytest.raises(ValueError, match="equal shapes"):
            session.execute(operation, a, b)


def test_compute_invalid_matrix_dimensions():
    with PersistentSession("cpu", memory_limit_bytes=80) as session:
        a = session.upload(np.ones(10))
        b = session.upload(np.ones(10))

        with pytest.raises(ValueError, match="2D arrays"):
            session.execute("matmul", a, b)


def test_compute_incompatible_matrix_shapes():
    with PersistentSession("cpu", memory_limit_bytes=84) as session:
        a = session.upload(np.ones((2, 3)))
        b = session.upload(np.ones((5, 3)))

        with pytest.raises(ValueError, match="Incompatible matrix"):
            session.execute("matmul", a, b)


def test_compute_unsupported_operation_with_budget():
    with PersistentSession("cpu", memory_limit_bytes=80) as session:
        a = session.upload(np.ones(10))
        b = session.upload(np.ones(10))

        with pytest.raises(ValueError, match="Unsupported operation"):
            session.execute("divide", a, b)


@pytest.mark.parametrize("operation", ["add", "multiply", "matmul"])
def test_compute_backend_failure_preserves_budget(operation):
    with PersistentSession("cpu", memory_limit_bytes=1200) as session:
        a = session.upload(np.ones((10, 10)))
        b = session.upload(np.ones((10, 10)))

        before = session.memory_stats

        with patch.object(
            session._device._backend,
            operation,
            side_effect=MemoryError("Simulated compute failure"),
        ):
            with pytest.raises(MemoryError, match="Simulated"):
                session.execute(operation, a, b)

        assert session.memory_stats == before
        assert session.memory_available_bytes == 400


import os


@pytest.fixture
def budget_gpu():
    if os.environ.get("CUD4ALL_TEST_OPENCL") != "1":
        pytest.skip("OpenCL tests disabled")

    def create(limit):
        return PersistentSession(
            "opencl", memory_limit_bytes=limit
        )

    return create


@pytest.mark.parametrize("limit", [400, 800])
def test_gpu_upload_allowed(budget_gpu, limit):
    with budget_gpu(limit) as session:
        a = session.upload(np.ones(100))

        assert a.backend == "opencl"
        assert session.memory_available_bytes == limit - 400

        np.testing.assert_array_equal(
            session.download(a), np.ones(100)
        )


@pytest.mark.parametrize("limit", [0, 399])
def test_gpu_upload_rejected(budget_gpu, limit):
    with budget_gpu(limit) as session:
        with patch.object(session._device._backend, "upload") as upload:
            with pytest.raises(MemoryBudgetExceeded):
                session.upload(np.ones(100))

            upload.assert_not_called()

        assert session.memory_stats == MemoryStats(0, 0, 0, 0)


@pytest.mark.parametrize("operation", ["add", "multiply", "matmul"])
def test_gpu_compute_exact_budget(budget_gpu, operation):
    with budget_gpu(1200) as session:
        a = session.upload(np.ones((10, 10)))
        b = session.upload(np.ones((10, 10)))

        result = session.execute(operation, a, b)

        assert result.backend == "opencl"
        assert session.memory_available_bytes == 0
        assert session.memory_stats == MemoryStats(
            3, 1200, 1200, 1200
        )

        expected = {
            "add": 2,
            "multiply": 1,
            "matmul": 10,
        }[operation]

        np.testing.assert_array_equal(
            session.download(result),
            np.full((10, 10), expected),
        )


@pytest.mark.parametrize("operation", ["add", "multiply", "matmul"])
def test_gpu_compute_rejected(budget_gpu, operation):
    with budget_gpu(1199) as session:
        a = session.upload(np.ones((10, 10)))
        b = session.upload(np.ones((10, 10)))

        before = session.memory_stats

        with patch.object(session._device._backend, operation) as compute:
            with pytest.raises(MemoryBudgetExceeded):
                session.execute(operation, a, b)

            compute.assert_not_called()

        assert session.memory_stats == before
        assert session.memory_available_bytes == 399


def test_gpu_rectangular_exact_budget(budget_gpu):
    with budget_gpu(14336) as session:
        a = session.upload(np.ones((32, 64)))
        b = session.upload(np.ones((64, 16)))

        result = session.execute("matmul", a, b)

        assert result.shape == (32, 16)
        assert session.memory_available_bytes == 0

        np.testing.assert_array_equal(
            session.download(result),
            np.full((32, 16), 64),
        )


def test_gpu_rectangular_rejected(budget_gpu):
    with budget_gpu(14335) as session:
        a = session.upload(np.ones((32, 64)))
        b = session.upload(np.ones((64, 16)))

        with patch.object(session._device._backend, "matmul") as compute:
            with pytest.raises(MemoryBudgetExceeded) as captured:
                session.execute("matmul", a, b)

            compute.assert_not_called()

        assert captured.value.requested_bytes == 2048
        assert captured.value.available_bytes == 2047
        assert session.memory_stats == MemoryStats(
            2, 12288, 12288, 12288
        )


def test_gpu_budget_recovery(budget_gpu):
    with budget_gpu(1200) as session:
        a = session.upload(np.ones(100))
        b = session.upload(np.ones(100))

        result = session.execute("add", a, b)
        session.synchronize()

        with pytest.raises(MemoryBudgetExceeded):
            session.execute("multiply", a, b)

        del result
        gc.collect()

        assert session.memory_available_bytes == 400

        result = session.execute("multiply", a, b)

        np.testing.assert_array_equal(
            session.download(result), np.ones(100)
        )

        assert session.memory_stats == MemoryStats(
            3, 1200, 1200, 1600
        )


def test_gpu_persistent_chain_budget(budget_gpu):
    with budget_gpu(2000) as session:
        a = session.upload(np.ones(100))
        b = session.upload(np.full(100, 2))

        r1 = session.execute("add", a, b)
        r2 = session.execute("multiply", r1, b)
        r3 = session.execute("add", r2, a)

        assert session.memory_available_bytes == 0
        assert session.memory_stats == MemoryStats(
            5, 2000, 2000, 2000
        )

        np.testing.assert_array_equal(
            session.download(r3), np.full(100, 7)
        )

        del r1, r2
        gc.collect()

        assert session.memory_available_bytes == 800


def test_gpu_budget_after_close(budget_gpu):
    with budget_gpu(400) as session:
        a = session.upload(np.ones(100))

    assert session.closed
    assert session.memory_available_bytes == 0

    with pytest.raises(RuntimeError, match="closed"):
        session.upload([1.0])

    del a
    gc.collect()

    assert session.memory_available_bytes == 400
    assert session.memory_stats == MemoryStats(
        0, 0, 400, 400
    )
