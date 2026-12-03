import gc
import weakref
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from cud4all.device import device
from cud4all.memory import MemoryStats, MemoryTracker


@pytest.fixture
def tracker():
    return MemoryTracker()


@pytest.fixture
def cpu():
    return device("cpu")


def test_empty_tracker(tracker):
    assert tracker.snapshot() == MemoryStats(0, 0, 0, 0)


def test_single_array(tracker, cpu):
    a = cpu.array(np.zeros(100, dtype=np.float32))

    assert tracker.track(a) is a
    assert tracker.snapshot() == MemoryStats(1, 400, 400, 400)


def test_multiple_arrays(tracker, cpu):
    a = tracker.track(cpu.array(np.zeros(100)))
    b = tracker.track(cpu.array(np.zeros(200)))

    assert tracker.snapshot() == MemoryStats(2, 1200, 1200, 1200)


def test_duplicate_tracking(tracker, cpu):
    a = cpu.array(np.zeros(100))

    tracker.track(a)
    tracker.track(a)
    tracker.track(a)

    assert tracker.snapshot() == MemoryStats(1, 400, 400, 400)


def test_array_collection(tracker, cpu):
    a = tracker.track(cpu.array(np.zeros(100)))
    reference = weakref.ref(a)

    del a
    gc.collect()

    assert reference() is None
    assert tracker.snapshot() == MemoryStats(0, 0, 400, 400)


def test_partial_collection(tracker, cpu):
    a = tracker.track(cpu.array(np.zeros(100)))
    b = tracker.track(cpu.array(np.zeros(200)))

    del a
    gc.collect()

    assert tracker.snapshot() == MemoryStats(1, 800, 1200, 1200)


def test_peak_and_cumulative_bytes(tracker, cpu):
    a = tracker.track(cpu.array(np.zeros(100)))

    del a
    gc.collect()

    b = tracker.track(cpu.array(np.zeros(200)))

    assert tracker.snapshot() == MemoryStats(1, 800, 800, 1200)


def test_matrix_accounting(tracker, cpu):
    a = tracker.track(cpu.array(np.zeros((32, 64))))

    assert tracker.snapshot() == MemoryStats(1, 8192, 8192, 8192)


def test_snapshot_independence(tracker, cpu):
    before = tracker.snapshot()
    a = tracker.track(cpu.array(np.zeros(100)))

    assert before == MemoryStats(0, 0, 0, 0)
    assert tracker.snapshot() == MemoryStats(1, 400, 400, 400)


def test_snapshot_immutable(tracker):
    stats = tracker.snapshot()

    with pytest.raises(FrozenInstanceError):
        stats.live_bytes = 100


@pytest.mark.parametrize("invalid", [
    None, 42, [1, 2, 3], np.zeros(10)
])
def test_invalid_array(tracker, invalid):
    with pytest.raises(TypeError, match="Expected a Cud4All Array"):
        tracker.track(invalid)

    assert tracker.snapshot() == MemoryStats(0, 0, 0, 0)


from cud4all.persistent import PersistentSession


def test_session_memory_initial():
    session = PersistentSession("cpu")
    assert session.memory_stats == MemoryStats(0, 0, 0, 0)


def test_session_memory_upload():
    session = PersistentSession("cpu")
    a = session.upload(np.zeros(100))

    assert session.memory_stats == MemoryStats(1, 400, 400, 400)


@pytest.mark.parametrize("operation", [
    "add", "multiply", "matmul"
])
def test_session_memory_operations(operation):
    session = PersistentSession("cpu")

    a = session.upload(np.ones((10, 10)))
    b = session.upload(np.ones((10, 10)))
    result = session.execute(operation, a, b)

    assert session.memory_stats == MemoryStats(
        3, 1200, 1200, 1200
    )


def test_session_memory_download():
    session = PersistentSession("cpu")
    a = session.upload(np.zeros(100))

    before = session.memory_stats
    host = session.download(a)

    assert session.memory_stats == before


def test_session_memory_collection():
    session = PersistentSession("cpu")

    a = session.upload(np.zeros(100))
    b = session.upload(np.zeros(100))
    result = session.execute("add", a, b)

    del a, b
    gc.collect()

    assert session.memory_stats == MemoryStats(
        1, 400, 1200, 1200
    )

    del result
    gc.collect()

    assert session.memory_stats == MemoryStats(
        0, 0, 1200, 1200
    )


def test_session_memory_isolation():
    first = PersistentSession("cpu")
    second = PersistentSession("cpu")

    a = first.upload(np.zeros(100))
    b = second.upload(np.zeros(200))

    assert first.memory_stats == MemoryStats(1, 400, 400, 400)
    assert second.memory_stats == MemoryStats(1, 800, 800, 800)


def test_session_memory_failed_operation():
    session = PersistentSession("cpu")

    a = session.upload(np.zeros(100))
    b = session.upload(np.zeros(200))

    before = session.memory_stats

    with pytest.raises(ValueError):
        session.execute("add", a, b)

    assert session.memory_stats == before


def test_session_memory_after_close():
    session = PersistentSession("cpu")
    a = session.upload(np.zeros(100))

    session.close()

    assert session.memory_stats == MemoryStats(1, 400, 400, 400)

    del a
    gc.collect()

    assert session.memory_stats == MemoryStats(0, 0, 400, 400)


@pytest.fixture
def memory_gpu():
    import os

    if os.environ.get("CUD4ALL_TEST_OPENCL") != "1":
        pytest.skip("OpenCL tests disabled")

    with PersistentSession("opencl") as session:
        yield session


def test_opencl_memory_initial(memory_gpu):
    assert memory_gpu.memory_stats == MemoryStats(0, 0, 0, 0)


def test_opencl_memory_upload(memory_gpu):
    a = memory_gpu.upload(np.zeros(100_000))

    assert memory_gpu.memory_stats == MemoryStats(
        1, 400_000, 400_000, 400_000
    )


@pytest.mark.parametrize("operation", [
    "add", "multiply", "matmul"
])
def test_opencl_memory_operations(memory_gpu, operation):
    a = memory_gpu.upload(np.ones((33, 33)))
    b = memory_gpu.upload(np.ones((33, 33)))

    result = memory_gpu.execute(operation, a, b)
    memory_gpu.synchronize()

    assert memory_gpu.memory_stats == MemoryStats(
        3, 13068, 13068, 13068
    )


def test_opencl_memory_chain(memory_gpu):
    a = memory_gpu.upload(np.ones(100_000))
    b = memory_gpu.upload(np.full(100_000, 2))

    r1 = memory_gpu.execute("add", a, b)
    r2 = memory_gpu.execute("multiply", r1, b)
    r3 = memory_gpu.execute("add", r2, a)

    memory_gpu.synchronize()

    assert memory_gpu.memory_stats == MemoryStats(
        5, 2_000_000, 2_000_000, 2_000_000
    )

    actual = memory_gpu.download(r3)
    np.testing.assert_array_equal(actual, 7)

    del a, b, r1, r2
    gc.collect()

    assert memory_gpu.memory_stats == MemoryStats(
        1, 400_000, 2_000_000, 2_000_000
    )

    del r3
    gc.collect()

    assert memory_gpu.memory_stats == MemoryStats(
        0, 0, 2_000_000, 2_000_000
    )


def test_opencl_memory_after_close(memory_gpu):
    a = memory_gpu.upload(np.zeros(100_000))

    memory_gpu.close()

    assert memory_gpu.memory_stats == MemoryStats(
        1, 400_000, 400_000, 400_000
    )

    del a
    gc.collect()

    assert memory_gpu.memory_stats == MemoryStats(
        0, 0, 400_000, 400_000
    )


def test_opencl_memory_rectangular_matmul(memory_gpu):
    a = memory_gpu.upload(np.ones((32, 64)))
    b = memory_gpu.upload(np.ones((64, 16)))

    result = memory_gpu.execute("matmul", a, b)
    memory_gpu.synchronize()

    assert result.shape == (32, 16)

    assert memory_gpu.memory_stats == MemoryStats(
        3, 14336, 14336, 14336
    )

    np.testing.assert_array_equal(
        memory_gpu.download(result), 64
    )


def test_tracker_collection_order(tracker, cpu):
    arrays = [
        tracker.track(cpu.array(np.zeros(size)))
        for size in (10, 20, 30)
    ]

    assert tracker.snapshot() == MemoryStats(3, 240, 240, 240)

    del arrays[1]
    gc.collect()

    assert tracker.snapshot() == MemoryStats(2, 160, 240, 240)

    arrays.clear()
    gc.collect()

    assert tracker.snapshot() == MemoryStats(0, 0, 240, 240)


def test_tracker_repeated_allocation_cycles(tracker, cpu):
    for cycle in range(1, 101):
        a = tracker.track(cpu.array(np.zeros(100)))

        assert tracker.snapshot() == MemoryStats(
            1, 400, 400, cycle * 400
        )

        del a

    gc.collect()

    assert tracker.snapshot() == MemoryStats(
        0, 0, 400, 40000
    )


def test_tracker_does_not_retain_itself(cpu):
    tracker = MemoryTracker()
    a = tracker.track(cpu.array([1, 2, 3]))

    tracker_reference = weakref.ref(tracker)

    del tracker
    gc.collect()

    assert tracker_reference() is None

    np.testing.assert_array_equal(a.numpy(), [1, 2, 3])


def test_tracker_shared_array(cpu):
    first = MemoryTracker()
    second = MemoryTracker()

    a = cpu.array(np.zeros(100))

    first.track(a)
    second.track(a)

    assert first.snapshot() == MemoryStats(1, 400, 400, 400)
    assert second.snapshot() == MemoryStats(1, 400, 400, 400)

    del a
    gc.collect()

    assert first.snapshot() == MemoryStats(0, 0, 400, 400)
    assert second.snapshot() == MemoryStats(0, 0, 400, 400)


def test_tracker_large_inventory(tracker, cpu):
    arrays = [
        tracker.track(cpu.array([1.0]))
        for _ in range(10000)
    ]

    assert tracker.snapshot() == MemoryStats(
        10000, 40000, 40000, 40000
    )

    del arrays[:5000]
    gc.collect()

    assert tracker.snapshot() == MemoryStats(
        5000, 20000, 40000, 40000
    )

    arrays.clear()
    gc.collect()

    assert tracker.snapshot() == MemoryStats(
        0, 0, 40000, 40000
    )


def test_tracker_duplicate_after_collection(tracker, cpu):
    a = tracker.track(cpu.array(np.zeros(100)))

    del a
    gc.collect()

    b = cpu.array(np.zeros(200))

    for _ in range(100):
        tracker.track(b)

    assert tracker.snapshot() == MemoryStats(
        1, 800, 800, 1200
    )
