"""Tests for the Adaptive Execution Engine."""

import numpy as np
import pytest

from cud4all.execution import AdaptiveExecutionEngine


prepare = AdaptiveExecutionEngine._prepare


@pytest.mark.parametrize(
    "operation",
    ["add", "multiply", "chain"],
)
def test_prepare_vectors(operation):
    a = [1, 2, 3]
    b = [4, 5, 6]

    x, y, size = prepare(operation, a, b)

    assert size == 3
    assert x.dtype == np.float32
    assert y.dtype == np.float32
    assert x.shape == (3,)
    assert y.shape == (3,)
    assert x.flags.c_contiguous
    assert y.flags.c_contiguous

    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(y, b)


@pytest.mark.parametrize("size", [1, 16, 64])
def test_prepare_matrices(size):
    a = np.ones((size, size), dtype=np.float64)
    b = np.ones_like(a)

    x, y, workload_size = prepare("matmul", a, b)

    assert workload_size == size
    assert x.shape == (size, size)
    assert y.shape == (size, size)
    assert x.dtype == np.float32
    assert y.dtype == np.float32


def test_prepare_noncontiguous():
    a = np.arange(20, dtype=np.float32)[::2]
    b = np.arange(20, dtype=np.float32)[1::2]

    x, y, size = prepare("add", a, b)

    assert size == 10
    assert x.flags.c_contiguous
    assert y.flags.c_contiguous

    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(y, b)


@pytest.mark.parametrize(
    "operation,a,b,message",
    [
        ("divide", [1], [2], "Unsupported operation"),
        ("add", [1], [1, 2], "Input shapes must match"),
        ("add", [], [], "Empty arrays"),
        ("multiply", [], [], "Empty arrays"),
        ("chain", [], [], "Empty arrays"),
        ("add", 1, 2, "One-dimensional vectors"),
        ("add", [[1]], [[2]], "One-dimensional vectors"),
        ("multiply", [[1]], [[2]], "One-dimensional vectors"),
        ("chain", [[1]], [[2]], "One-dimensional vectors"),
        ("matmul", [1, 2], [3, 4], "Square matrices"),
        ("matmul", [[1, 2]], [[3, 4]], "Square matrices"),
        ("matmul", 1, 2, "Square matrices"),
    ],
)
def test_prepare_invalid_inputs(operation, a, b, message):
    with pytest.raises(ValueError, match=message):
        prepare(operation, a, b)


from unittest.mock import Mock, patch

from cud4all.device import device
from cud4all.calibration import execute
from cud4all.stable_planner import StabilityDecision


@pytest.fixture
def cpu_engine():
    engine = AdaptiveExecutionEngine.__new__(
        AdaptiveExecutionEngine
    )

    engine._cpu = device("cpu")
    engine._gpu = None
    engine._planner = Mock()

    def plan(operation, size):
        return StabilityDecision(
            operation=operation,
            size=size,
            backend="cpu",
            policy="balanced",
            cpu_ms=1.0,
            gpu_ms=2.0,
            speedup=0.5,
            source="campaigns",
            reason="CPU selected",
            campaign_count=3,
            cpu_cv_percent=1.0,
            gpu_cv_percent=1.0,
            cpu_stability="stable",
            gpu_stability="stable",
        )

    engine._planner.plan.side_effect = plan

    return engine


@pytest.mark.parametrize(
    "operation",
    ["add", "multiply", "chain", "matmul"],
)
def test_cpu_execution(cpu_engine, operation):
    rng = np.random.default_rng(42)

    shape = (16, 16) if operation == "matmul" else (16,)

    a = rng.random(shape, dtype=np.float32)
    b = rng.random(shape, dtype=np.float32)

    expected = execute(operation, a, b)

    result = cpu_engine.execute(operation, a, b)

    np.testing.assert_allclose(
        result.numpy(), expected,
        rtol=2e-5,
        atol=1e-4,
    )

    assert result.executed_backend == "cpu"
    assert result.decision.backend == "cpu"
    assert result.device_name == "NumPy CPU"
    assert result.fallback_reason is None
    assert result.numpy().dtype == np.float32
    assert result.numpy().shape == shape

    cpu_engine._planner.plan.assert_called_once_with(
        operation, 16
    )


@pytest.mark.parametrize(
    "operation",
    ["add", "multiply", "chain", "matmul"],
)
def test_inputs_preserved(cpu_engine, operation):
    shape = (8, 8) if operation == "matmul" else (8,)

    a = np.full(shape, 0.25, dtype=np.float32)
    b = np.full(shape, 0.75, dtype=np.float32)

    original_a = a.copy()
    original_b = b.copy()

    cpu_engine.execute(operation, a, b)

    np.testing.assert_array_equal(a, original_a)
    np.testing.assert_array_equal(b, original_b)


def test_result_numpy_is_independent(cpu_engine):
    result = cpu_engine.execute(
        "add", [1, 2], [3, 4]
    )

    first = result.numpy()
    first[:] = -999

    np.testing.assert_array_equal(
        result.numpy(), [4, 6]
    )


def test_cpu_does_not_initialize_gpu(cpu_engine):
    with patch(
        "cud4all.execution.device",
        side_effect=AssertionError("Unexpected device creation"),
    ) as factory:

        result = cpu_engine.execute(
            "add", [1, 2], [3, 4]
        )

    factory.assert_not_called()

    assert result.executed_backend == "cpu"
    assert cpu_engine._gpu is None


def test_invalid_input_does_not_call_planner(cpu_engine):
    with pytest.raises(ValueError):
        cpu_engine.execute("add", [1], [1, 2])

    cpu_engine._planner.plan.assert_not_called()



@pytest.fixture
def gpu_engine(cpu_engine):
    from dataclasses import replace

    original_plan = cpu_engine._planner.plan.side_effect

    cpu_engine._planner.plan.side_effect = (
        lambda operation, size: replace(
            original_plan(operation, size),
            backend="opencl",
            reason="GPU selected",
        )
    )

    cpu_engine._hardware_fingerprint = "test-fingerprint"
    cpu_engine._selected_gpu = Mock()

    return cpu_engine


@pytest.mark.parametrize(
    "error",
    [ImportError, MemoryError, RuntimeError],
)
def test_gpu_initialization_fallback(gpu_engine, error):
    hardware = Mock(fingerprint="test-fingerprint")

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=hardware,
    ), patch(
        "cud4all.execution.device",
        side_effect=error("Simulated GPU failure"),
    ):
        result = gpu_engine.execute(
            "add", [1, 2], [3, 4]
        )

    assert result.decision.backend == "opencl"
    assert result.executed_backend == "cpu"
    assert error.__name__ in result.fallback_reason
    assert gpu_engine._gpu is None

    np.testing.assert_array_equal(
        result.numpy(), [4, 6]
    )


@pytest.mark.parametrize(
    "error",
    [
        ValueError,
        TypeError,
        AssertionError,
        AttributeError,
        KeyboardInterrupt,
    ],
)
def test_gpu_unexpected_error_propagates(gpu_engine, error):
    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="test-fingerprint"),
    ), patch(
        "cud4all.execution.device",
        side_effect=error("Unexpected failure"),
    ):
        with pytest.raises(error):
            gpu_engine.execute("add", [1], [2])


def test_gpu_recovery_after_failure(gpu_engine):
    gpu = Mock(name="GPU")
    gpu.name = "Simulated OpenCL GPU"

    expected = np.array([4, 6], dtype=np.float32)

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="test-fingerprint"),
    ), patch(
        "cud4all.execution.describe_device",
        return_value=gpu_engine._selected_gpu,
    ), patch(
        "cud4all.execution.device",
        side_effect=[
            RuntimeError("Temporary GPU failure"),
            gpu,
        ],
    ) as factory, patch.object(
        gpu_engine,
        "_run",
        return_value=expected,
    ):
        first = gpu_engine.execute(
            "add", [1, 2], [3, 4]
        )

        second = gpu_engine.execute(
            "add", [1, 2], [3, 4]
        )

    assert first.executed_backend == "cpu"
    assert first.fallback_reason is not None

    assert second.executed_backend == "opencl"
    assert second.fallback_reason is None
    assert second.device_name == "Simulated OpenCL GPU"

    assert factory.call_count == 2
    assert gpu_engine._gpu is gpu

    np.testing.assert_array_equal(
        second.numpy(), expected
    )



def test_hardware_fingerprint_mismatch(gpu_engine):
    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="changed-hardware"),
    ), patch(
        "cud4all.execution.device",
    ) as factory:

        result = gpu_engine.execute(
            "add", [1, 2], [3, 4]
        )

    factory.assert_not_called()

    assert result.decision.backend == "opencl"
    assert result.executed_backend == "cpu"
    assert "Hardware fingerprint changed" in result.fallback_reason
    assert gpu_engine._gpu is None

    np.testing.assert_array_equal(
        result.numpy(), [4, 6]
    )


def test_gpu_identity_mismatch(gpu_engine):
    gpu = Mock()

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="test-fingerprint"),
    ), patch(
        "cud4all.execution.device",
        return_value=gpu,
    ), patch(
        "cud4all.execution.describe_device",
        return_value=Mock(),
    ):
        result = gpu_engine.execute(
            "add", [1, 2], [3, 4]
        )

    assert result.decision.backend == "opencl"
    assert result.executed_backend == "cpu"
    assert "GPU identity differs" in result.fallback_reason
    assert gpu_engine._gpu is None

    gpu.array.assert_not_called()

    np.testing.assert_array_equal(
        result.numpy(), [4, 6]
    )


def test_cached_gpu_invalidated(gpu_engine):
    gpu = Mock()
    gpu_engine._gpu = gpu

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="changed-hardware"),
    ):
        result = gpu_engine.execute(
            "add", [1, 2], [3, 4]
        )

    assert result.executed_backend == "cpu"
    assert gpu_engine._gpu is None

    gpu.array.assert_not_called()


def test_valid_gpu_reused(gpu_engine):
    gpu = Mock()
    gpu.name = "Simulated OpenCL GPU"

    expected = np.array([4, 6], dtype=np.float32)

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="test-fingerprint"),
    ) as inspection, patch(
        "cud4all.execution.describe_device",
        return_value=gpu_engine._selected_gpu,
    ) as identity, patch(
        "cud4all.execution.device",
        return_value=gpu,
    ) as factory, patch.object(
        gpu_engine,
        "_run",
        return_value=expected,
    ):
        for _ in range(3):
            result = gpu_engine.execute(
                "add", [1, 2], [3, 4]
            )

            assert result.executed_backend == "opencl"
            assert result.fallback_reason is None

    factory.assert_called_once_with("opencl")

    assert inspection.call_count == 3
    assert identity.call_count == 3
    assert gpu_engine._gpu is gpu



@pytest.mark.parametrize(
    "phase",
    ["upload", "compute", "synchronize", "download"],
)
def test_gpu_execution_failure(gpu_engine, phase):
    gpu = Mock()
    gpu.name = "Simulated OpenCL GPU"

    # Use a real CPU backend to simulate GPU operations.
    simulated = device("cpu")

    gpu.array.side_effect = simulated.array
    gpu.synchronize.side_effect = simulated.synchronize

    gpu_engine._gpu = gpu

    if phase == "upload":
        gpu.array.side_effect = MemoryError(
            "Simulated upload failure"
        )

    elif phase == "compute":
        array = Mock()
        array.__add__ = Mock(
            side_effect=MemoryError(
                "Simulated compute failure"
            )
        )
        gpu.array.side_effect = None
        gpu.array.return_value = array

    elif phase == "synchronize":
        gpu.synchronize.side_effect = MemoryError(
            "Simulated synchronize failure"
        )

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="test-fingerprint"),
    ), patch(
        "cud4all.execution.describe_device",
        return_value=gpu_engine._selected_gpu,
    ):
        if phase == "download":
            from cud4all.array import Array

            original_numpy = Array.numpy

            def download(array):
                if array._backend is simulated._backend:
                    raise MemoryError(
                        "Simulated download failure"
                    )

                return original_numpy(array)

            with patch.object(Array, "numpy", download):
                result = gpu_engine.execute(
                    "add", [1, 2], [3, 4]
                )
        else:
            result = gpu_engine.execute(
                "add", [1, 2], [3, 4]
            )

    assert result.decision.backend == "opencl"
    assert result.executed_backend == "cpu"
    assert phase in result.fallback_reason
    assert gpu_engine._gpu is None

    np.testing.assert_array_equal(
        result.numpy(), [4, 6]
    )


def test_cpu_failure_propagates(cpu_engine):
    with patch.object(
        cpu_engine._cpu,
        "array",
        side_effect=RuntimeError("CPU failure"),
    ):
        with pytest.raises(RuntimeError, match="CPU failure"):
            cpu_engine.execute("add", [1], [2])


def test_fallback_cpu_failure_propagates(gpu_engine):
    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="test-fingerprint"),
    ), patch(
        "cud4all.execution.device",
        side_effect=RuntimeError("GPU failure"),
    ), patch.object(
        gpu_engine._cpu,
        "array",
        side_effect=RuntimeError("CPU failure"),
    ):
        with pytest.raises(RuntimeError, match="CPU failure"):
            gpu_engine.execute("add", [1], [2])

    assert gpu_engine._gpu is None



@pytest.fixture
def constructor_context(tmp_path):
    import json

    paths = []

    for index in range(2):
        path = tmp_path / f"campaign-{index}.json"

        path.write_text(
            json.dumps({"campaign": index}),
            encoding="utf-8",
        )

        paths.append(path)

    return paths


def test_constructor_shared_inventory(constructor_context):
    hardware = Mock(fingerprint="test-fingerprint")
    selected = Mock()
    measurements = Mock()

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=hardware,
    ) as inspection, patch(
        "cud4all.execution._analyze_campaigns",
        return_value=measurements,
    ) as analyze, patch(
        "cud4all.execution.select_device",
        return_value=selected,
    ), patch(
        "cud4all.execution.StabilityAwarePlanner",
    ) as planner, patch(
        "cud4all.execution.device",
    ) as factory:

        engine = AdaptiveExecutionEngine(
            constructor_context,
            policy="latency",
            minimum_speedup=1.25,
        )

    assert inspection.call_count == 2

    reports, provider = analyze.call_args.args

    assert reports == [
        {"campaign": 0},
        {"campaign": 1},
    ]

    assert provider() is hardware
    assert engine._hardware_fingerprint == hardware.fingerprint
    assert engine._selected_gpu is selected
    assert engine._gpu is None

    planner.assert_called_once_with(
        measurements,
        policy="latency",
        minimum_speedup=1.25,
    )

    factory.assert_called_once_with("cpu")


def test_constructor_hardware_changed(constructor_context):
    with patch(
        "cud4all.execution.inspect_hardware",
        side_effect=[
            Mock(fingerprint="original"),
            Mock(fingerprint="changed"),
        ],
    ), patch(
        "cud4all.execution._analyze_campaigns",
    ), patch(
        "cud4all.execution.device",
    ) as factory:

        with pytest.raises(
            RuntimeError,
            match="Hardware changed during engine initialization",
        ):
            AdaptiveExecutionEngine(constructor_context)

    factory.assert_not_called()


def test_constructor_incompatible_campaigns(constructor_context):
    with patch(
        "cud4all.execution.inspect_hardware",
    ), patch(
        "cud4all.execution._analyze_campaigns",
        side_effect=ValueError("Incompatible campaign"),
    ), patch(
        "cud4all.execution.device",
    ) as factory:

        with pytest.raises(
            ValueError,
            match="Incompatible campaign",
        ):
            AdaptiveExecutionEngine(constructor_context)

    factory.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        '{"value": 1, "value": 2}',
        '{"value": NaN}',
        '{"value": Infinity}',
        '{"value": 1e999}',
        '{"invalid":',
    ],
)
def test_constructor_invalid_json(tmp_path, payload):
    path = tmp_path / "campaign-invalid.json"
    path.write_text(payload, encoding="utf-8")

    with patch(
        "cud4all.execution.inspect_hardware",
    ), patch(
        "cud4all.execution._analyze_campaigns",
    ) as analyze, patch(
        "cud4all.execution.device",
    ) as factory:

        with pytest.raises(ValueError):
            AdaptiveExecutionEngine([path])

    analyze.assert_not_called()
    factory.assert_not_called()


def test_constructor_missing_file(tmp_path):
    with patch(
        "cud4all.execution.inspect_hardware",
    ), patch(
        "cud4all.execution.device",
    ) as factory:

        with pytest.raises(FileNotFoundError):
            AdaptiveExecutionEngine(
                [tmp_path / "missing.json"]
            )

    factory.assert_not_called()



@pytest.mark.parametrize(
    "error",
    [
        RuntimeError,
        ImportError,
        ValueError,
        TypeError,
        AssertionError,
        AttributeError,
    ],
)
def test_gpu_compute_error_propagates(gpu_engine, error):
    gpu = Mock()
    gpu_engine._gpu = gpu

    with patch(
        "cud4all.execution.inspect_hardware",
        return_value=Mock(fingerprint="test-fingerprint"),
    ), patch(
        "cud4all.execution.describe_device",
        return_value=gpu_engine._selected_gpu,
    ), patch.object(
        gpu_engine,
        "_run",
        side_effect=error("Unexpected compute failure"),
    ) as run:

        with pytest.raises(
            error,
            match="Unexpected compute failure",
        ):
            gpu_engine.execute("add", [1], [2])

    assert run.call_count == 1
    assert run.call_args.args[0] is gpu
    assert gpu_engine._gpu is None


@pytest.mark.parametrize("preparing", [True, False])
def test_opencl_error_is_recoverable(preparing):
    cl = pytest.importorskip("pyopencl")

    from cud4all.execution import _recoverable_gpu_error

    assert _recoverable_gpu_error(
        cl.Error("Simulated OpenCL failure"),
        preparing=preparing,
    )


@pytest.mark.parametrize("preparing", [True, False])
def test_memory_error_is_recoverable(preparing):
    from cud4all.execution import _recoverable_gpu_error

    assert _recoverable_gpu_error(
        MemoryError("Allocation failed"),
        preparing=preparing,
    )


def test_hybrid_guard_gpu_failure_and_recovery(
    gpu_engine,
):
    from unittest.mock import Mock, patch

    gpu_engine._system_check_interval = 5.0
    gpu_engine._cached_system = None
    gpu_engine._system_checked_at = None

    gpu = Mock()
    gpu.name = "Test GPU"

    a = np.ones(8, dtype=np.float32)
    b = np.ones(8, dtype=np.float32)
    expected = a + b

    first_system = Mock()
    second_system = Mock()

    with (
        patch(
            "cud4all.execution.monotonic",
            side_effect=[0.0, 1.0],
        ),
        patch(
            "cud4all.execution.inspect_system",
            side_effect=[first_system, second_system],
        ) as system,
        patch(
            "cud4all.execution.inspect_opencl",
            return_value=((), "available"),
        ) as opencl,
        patch(
            "cud4all.execution.HardwareInfo"
        ) as inventory,
        patch(
            "cud4all.execution.describe_device",
            return_value=gpu_engine._selected_gpu,
        ),
        patch(
            "cud4all.execution.device",
            return_value=gpu,
        ) as factory,
        patch.object(
            gpu_engine,
            "_run",
            side_effect=[
                MemoryError("Simulated GPU failure"),
                expected.copy(),
                expected.copy(),
            ],
        ) as run,
    ):
        inventory.return_value.fingerprint = (
            gpu_engine._hardware_fingerprint
        )

        failed = gpu_engine.execute("add", a, b)

        assert failed.executed_backend == "cpu"
        assert "MemoryError" in failed.fallback_reason

        assert gpu_engine._gpu is None
        assert gpu_engine._cached_system is None
        assert gpu_engine._system_checked_at is None

        np.testing.assert_array_equal(
            failed.numpy(), expected
        )

        recovered = gpu_engine.execute("add", a, b)

        assert recovered.executed_backend == "opencl"
        assert recovered.fallback_reason is None
        assert gpu_engine._cached_system is second_system
        assert gpu_engine._system_checked_at == 1.0

        np.testing.assert_array_equal(
            recovered.numpy(), expected
        )

        assert system.call_count == 2
        assert opencl.call_count == 2
        assert factory.call_count == 2
        assert run.call_count == 3

        assert run.call_args_list[0].args[0] is gpu
        assert run.call_args_list[1].args[0] is gpu_engine._cpu
        assert run.call_args_list[2].args[0] is gpu
