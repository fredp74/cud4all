import gc
import weakref

import pytest

from cud4all import device
from cud4all.memory import MemoryTracker


@pytest.fixture
def tracker():
    return MemoryTracker()


@pytest.fixture
def cpu():
    return device("cpu")


def test_untracked_array(tracker, cpu):
    array = cpu.array([1, 2, 3])
    assert tracker.contains(array) is False


def test_tracked_array(tracker, cpu):
    array = tracker.track(cpu.array([1, 2, 3]))
    assert tracker.contains(array) is True


def test_identity_not_content(tracker, cpu):
    a = tracker.track(cpu.array([1, 2, 3]))
    b = cpu.array([1, 2, 3])

    assert tracker.contains(a) is True
    assert tracker.contains(b) is False


def test_tracker_isolation(tracker, cpu):
    other = MemoryTracker()
    array = tracker.track(cpu.array([1, 2, 3]))

    assert tracker.contains(array) is True
    assert other.contains(array) is False


def test_duplicate_tracking(tracker, cpu):
    array = tracker.track(cpu.array([1, 2, 3]))
    tracker.track(array)

    assert tracker.contains(array) is True
    assert tracker.snapshot().live_arrays == 1


def test_invalid_object(tracker):
    for value in (None, 42, "array", [], object()):
        assert tracker.contains(value) is False


def test_membership_preserves_accounting(tracker, cpu):
    a = tracker.track(cpu.array([1, 2, 3]))
    b = cpu.array([4, 5, 6])

    before = tracker.snapshot()

    for _ in range(100):
        assert tracker.contains(a) is True
        assert tracker.contains(b) is False

    assert tracker.snapshot() == before


def test_membership_does_not_retain_array(tracker, cpu):
    array = tracker.track(cpu.array([1, 2, 3]))
    reference = weakref.ref(array)

    assert tracker.contains(array) is True

    del array
    gc.collect()

    assert reference() is None
    assert tracker.snapshot().live_arrays == 0
    assert tracker.snapshot().live_bytes == 0
