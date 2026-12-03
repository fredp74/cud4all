from unittest.mock import Mock, patch

import pytest

from cud4all.execution import AdaptiveExecutionEngine


@pytest.fixture
def guard_engine():
    engine = AdaptiveExecutionEngine.__new__(
        AdaptiveExecutionEngine
    )
    engine._system_check_interval = 5.0
    engine._cached_system = None
    engine._system_checked_at = None
    return engine


def test_strict_guard(guard_engine):
    guard_engine._system_check_interval = 0.0

    with patch(
        "cud4all.execution.inspect_hardware"
    ) as inspect:
        guard_engine._inspect_execution_hardware()
        guard_engine._inspect_execution_hardware()

        assert inspect.call_count == 2


@pytest.mark.parametrize(
    "times, expected_system_calls",
    [
        ([0.0, 1.0, 4.999], 1),
        ([0.0, 5.0], 2),
        ([0.0, 6.0], 2),
        ([0.0, 5.0, 9.0, 10.0], 3),
    ],
)
def test_system_cache_expiration(
    guard_engine,
    times,
    expected_system_calls,
):
    with (
        patch(
            "cud4all.execution.monotonic",
            side_effect=times,
        ),
        patch(
            "cud4all.execution.inspect_system"
        ) as system,
        patch(
            "cud4all.execution.inspect_opencl",
            return_value=((), "no_gpu"),
        ) as opencl,
    ):
        for _ in times:
            guard_engine._inspect_execution_hardware()

        assert system.call_count == expected_system_calls
        assert opencl.call_count == len(times)


def test_system_cache_invalidation(guard_engine):
    first = Mock()
    second = Mock()

    with (
        patch(
            "cud4all.execution.monotonic",
            side_effect=[0.0, 1.0],
        ),
        patch(
            "cud4all.execution.inspect_system",
            side_effect=[first, second],
        ) as system,
        patch(
            "cud4all.execution.inspect_opencl",
            return_value=((), "no_gpu"),
        ),
    ):
        before = guard_engine._inspect_execution_hardware()

        guard_engine._invalidate_system_cache()

        assert guard_engine._cached_system is None
        assert guard_engine._system_checked_at is None

        after = guard_engine._inspect_execution_hardware()

        assert before.system is first
        assert after.system is second
        assert system.call_count == 2


def test_opencl_inventory_always_refreshed(guard_engine):
    first = Mock()
    second = Mock()

    with (
        patch(
            "cud4all.execution.monotonic",
            side_effect=[0.0, 1.0],
        ),
        patch(
            "cud4all.execution.inspect_system"
        ) as system,
        patch(
            "cud4all.execution.inspect_opencl",
            side_effect=[
                ((first,), "available"),
                ((second,), "available"),
            ],
        ) as opencl,
    ):
        before = guard_engine._inspect_execution_hardware()
        after = guard_engine._inspect_execution_hardware()

        assert before.devices == (first,)
        assert after.devices == (second,)
        assert before.system is after.system
        assert system.call_count == 1
        assert opencl.call_count == 2


@pytest.mark.parametrize(
    "interval",
    [
        -1,
        -0.001,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        "5",
        [],
        {},
        1j,
    ],
)
def test_invalid_system_check_interval(interval):
    with patch(
        "cud4all.execution.inspect_hardware"
    ) as inspect:

        with pytest.raises(
            ValueError,
            match="Invalid system check interval",
        ):
            AdaptiveExecutionEngine(
                [],
                system_check_interval=interval,
            )

        inspect.assert_not_called()


@pytest.mark.parametrize(
    "interval",
    [0, 0.0, 0.001, 1, 5.0, 60.0],
)
def test_valid_system_check_interval(interval):
    with patch(
        "cud4all.execution.inspect_hardware",
        side_effect=RuntimeError("Inspection reached"),
    ) as inspect:

        with pytest.raises(
            RuntimeError,
            match="Inspection reached",
        ):
            AdaptiveExecutionEngine(
                [],
                system_check_interval=interval,
            )

        inspect.assert_called_once()


def test_gpu_change_detected_inside_cache_window(
    guard_engine,
):
    from cud4all.hardware import inspect_hardware
    from dataclasses import replace

    original = inspect_hardware(
        include_opencl=False
    )

    with (
        patch(
            "cud4all.execution.monotonic",
            side_effect=[0.0, 1.0],
        ),
        patch(
            "cud4all.execution.inspect_system",
            return_value=original.system,
        ) as system,
        patch(
            "cud4all.execution.inspect_opencl",
            side_effect=[
                ((), "no_gpu"),
                ((), "enumeration_failed"),
            ],
        ),
    ):
        before = guard_engine._inspect_execution_hardware()
        after = guard_engine._inspect_execution_hardware()

        assert before.fingerprint != after.fingerprint
        assert system.call_count == 1


def test_system_change_detected_after_expiration(
    guard_engine,
):
    from cud4all.hardware import inspect_system
    from dataclasses import replace

    original = inspect_system()

    changed = replace(
        original,
        numpy="changed-version",
    )

    with (
        patch(
            "cud4all.execution.monotonic",
            side_effect=[0.0, 4.999, 5.0],
        ),
        patch(
            "cud4all.execution.inspect_system",
            side_effect=[original, changed],
        ) as system,
        patch(
            "cud4all.execution.inspect_opencl",
            return_value=((), "no_gpu"),
        ) as opencl,
    ):
        first = guard_engine._inspect_execution_hardware()
        cached = guard_engine._inspect_execution_hardware()
        refreshed = guard_engine._inspect_execution_hardware()

        assert first.fingerprint == cached.fingerprint
        assert first.fingerprint != refreshed.fingerprint

        assert system.call_count == 2
        assert opencl.call_count == 3
