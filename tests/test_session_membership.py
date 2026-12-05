import os

import numpy as np
import pytest

from cud4all.persistent import PersistentSession


@pytest.fixture(params=["cpu", "opencl"])
def session(request):
    if request.param == "opencl":
        if os.environ.get("CUD4ALL_TEST_OPENCL") != "1":
            pytest.skip("OpenCL tests disabled")

    with PersistentSession(request.param) as session:
        yield session


def test_registered_upload(session):
    a = session.upload([1, 2, 3])
    np.testing.assert_array_equal(
        session.download(a), [1, 2, 3]
    )


@pytest.mark.parametrize(
    "operation", ["add", "multiply", "matmul"]
)
def test_registered_result(session, operation):
    a = session.upload(np.ones((2, 2)))
    b = session.upload(np.ones((2, 2)))

    result = session.execute(operation, a, b)

    assert session._memory.contains(result)
    assert session.download(result).shape == (2, 2)
    assert session.memory_stats.live_arrays == 3


def test_unregistered_download(session):
    a = session._device.array([1, 2, 3])

    with pytest.raises(ValueError, match="not registered"):
        session.download(a)


@pytest.mark.parametrize(
    "operation", ["add", "multiply", "matmul"]
)
def test_unregistered_operand(session, operation):
    a = session.upload(np.ones((2, 2)))
    b = session._device.array(np.ones((2, 2)))

    before = session.memory_stats

    with pytest.raises(ValueError, match="not registered"):
        session.execute(operation, a, b)

    with pytest.raises(ValueError, match="not registered"):
        session.execute(operation, b, a)

    assert session.memory_stats == before


def test_foreign_session_array(session):
    with PersistentSession(session.backend) as other:
        a = session.upload([1, 2, 3])
        b = other.upload([1, 2, 3])

        with pytest.raises(ValueError, match="another session"):
            session.execute("add", a, b)

        with pytest.raises(ValueError, match="another session"):
            session.download(b)


def test_recovery_after_rejection(session):
    a = session.upload([1, 2, 3])
    b = session._device.array([4, 5, 6])

    with pytest.raises(ValueError, match="not registered"):
        session.execute("add", a, b)

    c = session.upload([4, 5, 6])
    result = session.execute("add", a, c)

    np.testing.assert_array_equal(
        session.download(result), [5, 7, 9]
    )
