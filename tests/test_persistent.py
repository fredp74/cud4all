"""Tests for persistent compute sessions."""

import numpy as np
import pytest

from cud4all.persistent import PersistentSession


@pytest.fixture
def session():
    return PersistentSession("cpu")


def test_cpu_backend(session):
    assert session.backend == "cpu"
    assert session.name == "NumPy CPU"


def test_upload_download(session):
    data = np.arange(100, dtype=np.float32)
    resident = session.upload(data)

    np.testing.assert_array_equal(
        session.download(resident), data
    )


@pytest.mark.parametrize("operation", [
    "add", "multiply", "matmul"
])
def test_operations(session, operation):
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    b = np.full((4, 4), 2, dtype=np.float32)

    expected = {
        "add": np.add,
        "multiply": np.multiply,
        "matmul": np.matmul,
    }[operation](a, b)

    result = session.execute(
        operation,
        session.upload(a),
        session.upload(b),
    )

    session.synchronize()

    assert result.backend == "cpu"

    np.testing.assert_allclose(
        session.download(result), expected
    )


def test_chained_operations(session):
    a = np.arange(100, dtype=np.float32)
    b = np.full(100, 2, dtype=np.float32)

    ga = session.upload(a)
    gb = session.upload(b)

    r1 = session.execute("add", ga, gb)
    r2 = session.execute("multiply", r1, gb)
    r3 = session.execute("add", r2, ga)

    np.testing.assert_array_equal(
        session.download(r3),
        ((a + b) * b) + a,
    )


def test_upload_independence(session):
    data = np.arange(10, dtype=np.float32)
    expected = data.copy()

    resident = session.upload(data)
    data[:] = 0

    np.testing.assert_array_equal(
        session.download(resident), expected
    )


def test_download_independence(session):
    data = np.arange(10, dtype=np.float32)
    resident = session.upload(data)

    downloaded = session.download(resident)
    downloaded[:] = 0

    np.testing.assert_array_equal(
        session.download(resident), data
    )


@pytest.mark.parametrize("operation", [
    "add", "multiply", "matmul"
])
def test_cross_session_operations(session, operation):
    other = PersistentSession("cpu")

    a = session.upload(np.ones((4, 4), dtype=np.float32))
    b = other.upload(np.ones((4, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="another session"):
        session.execute(operation, a, b)


def test_cross_session_download(session):
    other = PersistentSession("cpu")
    resident = other.upload([1, 2, 3])

    with pytest.raises(ValueError, match="another session"):
        session.download(resident)


def test_invalid_operation(session):
    a = session.upload([1, 2, 3])

    with pytest.raises(ValueError, match="Unsupported operation"):
        session.execute("divide", a, a)


@pytest.mark.parametrize("invalid", [
    None, 42, [1, 2, 3], np.ones(3)
])
def test_invalid_operand(session, invalid):
    a = session.upload([1, 2, 3])

    with pytest.raises(TypeError, match="Expected a Cud4All Array"):
        session.execute("add", a, invalid)


@pytest.mark.parametrize("invalid", [
    None, 42, [1, 2, 3], np.ones(3)
])
def test_invalid_download(session, invalid):
    with pytest.raises(TypeError, match="Expected a Cud4All Array"):
        session.download(invalid)


@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_incompatible_shapes(session, operation):
    a = session.upload([1, 2, 3])
    b = session.upload([1, 2])

    with pytest.raises(ValueError, match="equal shapes"):
        session.execute(operation, a, b)


def test_incompatible_matmul(session):
    a = session.upload(np.ones((2, 3)))
    b = session.upload(np.ones((4, 2)))

    with pytest.raises(ValueError, match="Incompatible matrix shapes"):
        session.execute("matmul", a, b)


def test_unsupported_backend():
    with pytest.raises(ValueError, match="Unsupported backend"):
        PersistentSession("invalid")


@pytest.fixture(scope="module")
def gpu_session():
    import os

    if os.environ.get("CUD4ALL_TEST_OPENCL") != "1":
        pytest.skip("OpenCL tests disabled")

    return PersistentSession("opencl")


def test_opencl_backend(gpu_session):
    assert gpu_session.backend == "opencl"
    assert gpu_session.name


@pytest.mark.parametrize("operation", [
    "add", "multiply", "matmul"
])
def test_opencl_operations(gpu_session, operation):
    rng = np.random.default_rng(42)

    a = rng.random((33, 33), dtype=np.float32)
    b = rng.random((33, 33), dtype=np.float32)

    expected = {
        "add": np.add,
        "multiply": np.multiply,
        "matmul": np.matmul,
    }[operation](a, b)

    result = gpu_session.execute(
        operation,
        gpu_session.upload(a),
        gpu_session.upload(b),
    )

    gpu_session.synchronize()

    assert result.backend == "opencl"

    np.testing.assert_allclose(
        gpu_session.download(result),
        expected, rtol=2e-5, atol=1e-4,
    )


def test_opencl_persistence(gpu_session):
    from unittest.mock import patch

    rng = np.random.default_rng(42)
    a = rng.random(100_000, dtype=np.float32)
    b = rng.random(100_000, dtype=np.float32)

    backend = gpu_session._device._backend

    with patch.object(
        backend, "upload", wraps=backend.upload
    ) as uploads, patch.object(
        backend, "download", wraps=backend.download
    ) as downloads, patch.object(
        backend, "allocate", wraps=backend.allocate
    ) as allocations:

        ga = gpu_session.upload(a)
        gb = gpu_session.upload(b)

        r1 = gpu_session.execute("add", ga, gb)
        r2 = gpu_session.execute("multiply", r1, gb)
        r3 = gpu_session.execute("add", r2, ga)

        gpu_session.synchronize()

        assert uploads.call_count == 2
        assert downloads.call_count == 0
        assert allocations.call_count == 3

        actual = gpu_session.download(r3)

        assert downloads.call_count == 1

    np.testing.assert_allclose(
        actual, ((a + b) * b) + a,
        rtol=2e-5, atol=1e-4,
    )


def test_opencl_upload_independence(gpu_session):
    data = np.arange(100, dtype=np.float32)
    expected = data.copy()

    resident = gpu_session.upload(data)
    data[:] = 0

    np.testing.assert_array_equal(
        gpu_session.download(resident), expected
    )


def test_opencl_download_independence(gpu_session):
    data = np.arange(100, dtype=np.float32)
    resident = gpu_session.upload(data)

    downloaded = gpu_session.download(resident)
    downloaded[:] = 0

    np.testing.assert_array_equal(
        gpu_session.download(resident), data
    )


def test_opencl_session_isolation(gpu_session):
    other = PersistentSession("opencl")

    a = gpu_session.upload([1, 2, 3])
    b = other.upload([4, 5, 6])

    with pytest.raises(ValueError, match="another session"):
        gpu_session.execute("add", a, b)

    with pytest.raises(ValueError, match="another session"):
        gpu_session.download(b)


def test_session_initially_open(session):
    assert session.closed is False


def test_session_close(session):
    session.close()
    assert session.closed is True


def test_close_idempotent(session):
    from unittest.mock import patch

    with patch.object(
        session._device,
        "synchronize",
        wraps=session._device.synchronize,
    ) as sync:
        session.close()
        session.close()
        session.close()

        assert sync.call_count == 1
        assert session.closed is True


@pytest.mark.parametrize("operation", [
    "upload", "execute", "download",
    "synchronize", "enter"
])
def test_closed_session_rejects_operations(session, operation):
    resident = session.upload([1, 2, 3])
    session.close()

    actions = {
        "upload": lambda: session.upload([1, 2, 3]),
        "execute": lambda: session.execute(
            "add", resident, resident
        ),
        "download": lambda: session.download(resident),
        "synchronize": session.synchronize,
        "enter": session.__enter__,
    }

    with pytest.raises(
        RuntimeError, match="Persistent session is closed"
    ):
        actions[operation]()


def test_closed_session_metadata(session):
    backend = session.backend
    name = session.name

    session.close()

    assert session.backend == backend
    assert session.name == name


def test_context_manager():
    with PersistentSession("cpu") as session:
        assert session.closed is False

        a = session.upload([1, 2, 3])
        result = session.execute("add", a, a)

        np.testing.assert_array_equal(
            session.download(result), [2, 4, 6]
        )

    assert session.closed is True


def test_context_manager_exception():
    with pytest.raises(ValueError, match="Original error"):
        with PersistentSession("cpu") as session:
            raise ValueError("Original error")

    assert session.closed is True


def test_close_synchronization_failure(session):
    from unittest.mock import patch

    with patch.object(
        session._device,
        "synchronize",
        side_effect=RuntimeError("Synchronization failed"),
    ) as sync:

        with pytest.raises(
            RuntimeError, match="Synchronization failed"
        ):
            session.close()

        assert session.closed is True

        session.close()
        assert sync.call_count == 1

    with pytest.raises(RuntimeError, match="session is closed"):
        session.upload([1, 2, 3])


def test_context_cleanup_failure(session):
    from unittest.mock import patch

    with patch.object(
        session._device,
        "synchronize",
        side_effect=RuntimeError("Cleanup failed"),
    ):
        with pytest.raises(RuntimeError, match="Cleanup failed"):
            with session:
                pass

    assert session.closed is True


def test_context_preserves_original_exception(session):
    from unittest.mock import patch

    with patch.object(
        session._device,
        "synchronize",
        side_effect=RuntimeError("Cleanup failed"),
    ):
        with pytest.raises(
            ValueError, match="Original error"
        ) as captured:
            with session:
                raise ValueError("Original error")

    assert session.closed is True

    if hasattr(captured.value, "add_note"):
        assert any(
            "Cleanup failed" in note
            for note in captured.value.__notes__
        )


def test_close_keyboard_interrupt(session):
    from unittest.mock import patch

    with patch.object(
        session._device,
        "synchronize",
        side_effect=KeyboardInterrupt,
    ):
        with pytest.raises(KeyboardInterrupt):
            session.close()

    assert session.closed is True


@pytest.fixture
def lifecycle_gpu():
    import os

    if os.environ.get("CUD4ALL_TEST_OPENCL") != "1":
        pytest.skip("OpenCL tests disabled")

    with PersistentSession("opencl") as gpu:
        yield gpu


def test_opencl_close_pending_compute(lifecycle_gpu):
    from unittest.mock import patch

    gpu = lifecycle_gpu

    a = gpu.upload(np.ones(100_000, dtype=np.float32))
    result = gpu.execute("add", a, a)

    with patch.object(
        gpu._device,
        "synchronize",
        wraps=gpu._device.synchronize,
    ) as sync:
        gpu.close()
        gpu.close()

        assert sync.call_count == 1

    assert gpu.closed is True

    np.testing.assert_array_equal(
        result.numpy(),
        np.full(100_000, 2, dtype=np.float32),
    )


def test_opencl_context_manager(lifecycle_gpu):
    gpu = lifecycle_gpu

    with gpu:
        a = gpu.upload([1, 2, 3])
        result = gpu.execute("multiply", a, a)

        np.testing.assert_array_equal(
            gpu.download(result), [1, 4, 9]
        )

    assert gpu.closed is True


@pytest.mark.parametrize("operation", [
    "upload", "execute", "download",
    "synchronize", "enter"
])
def test_opencl_closed_session(lifecycle_gpu, operation):
    gpu = lifecycle_gpu
    resident = gpu.upload([1, 2, 3])

    gpu.close()

    actions = {
        "upload": lambda: gpu.upload([1, 2, 3]),
        "execute": lambda: gpu.execute(
            "add", resident, resident
        ),
        "download": lambda: gpu.download(resident),
        "synchronize": gpu.synchronize,
        "enter": gpu.__enter__,
    }

    with pytest.raises(
        RuntimeError, match="Persistent session is closed"
    ):
        actions[operation]()
