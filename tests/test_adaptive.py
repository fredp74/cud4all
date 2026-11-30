"""Tests for performance profiles and adaptive planning."""

import copy
import json
from pathlib import Path

import pytest

from cud4all.profile import PerformanceProfile
from cud4all.planner import AdaptivePlanner


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


@pytest.fixture(params=["680m", "rx7600"])
def profile(request):

    return PerformanceProfile.load(
        RESULTS / f"{request.param}-api-compute.json"
    )


@pytest.fixture
def raw_report():

    return json.loads(
        (RESULTS / "rx7600-api-compute.json")
        .read_text(encoding="utf-8")
    )


def test_profile_count(profile):
    assert profile.count == 24


def test_profile_repeats(profile):
    assert profile.repeats == 5


@pytest.mark.parametrize(
    "operation",
    ["add", "multiply", "chain", "matmul"],
)
def test_operation_measurements(profile, operation):

    rows = profile.measurements(operation)

    assert len(rows) == 6

    sizes = [row.size for row in rows]

    assert sizes == sorted(sizes)


def test_exact_measurement(profile):

    row = profile.exact("chain", 1_000_000)

    assert row is not None
    assert row.size == 1_000_000
    assert row.speedup > 0


def test_missing_measurement(profile):

    assert profile.exact("chain", 2_000_000) is None


def test_calibration_bounds(profile):

    lower, upper = profile.bounds(
        "chain", 2_000_000
    )

    assert lower.size == 1_000_000
    assert upper.size == 5_000_000


def test_exact_bounds(profile):

    lower, upper = profile.bounds(
        "chain", 1_000_000
    )

    assert lower == upper


def test_bounds_below_range(profile):

    lower, upper = profile.bounds("add", 10)

    assert lower is None
    assert upper.size == 1000


def test_bounds_above_range(profile):

    lower, upper = profile.bounds(
        "chain", 20_000_000
    )

    assert lower.size == 10_000_000
    assert upper is None


def test_small_workload_cpu(profile):

    decision = AdaptivePlanner(profile).plan(
        "add", 1000
    )

    assert decision.backend == "cpu"
    assert decision.source == "measured"


def test_large_chain_gpu(profile):

    decision = AdaptivePlanner(profile).plan(
        "chain", 10_000_000
    )

    assert decision.backend == "opencl"
    assert decision.source == "measured"
    assert decision.speedup > 3


def test_interpolated_workload(profile):

    planner = AdaptivePlanner(profile)

    decision = planner.plan("chain", 2_000_000)

    lower, upper = profile.bounds(
        "chain", 2_000_000
    )

    expected_cpu = (
        lower.cpu.total_ms
        + 0.25 * (
            upper.cpu.total_ms
            - lower.cpu.total_ms
        )
    )

    expected_gpu = (
        lower.opencl.total_ms
        + 0.25 * (
            upper.opencl.total_ms
            - lower.opencl.total_ms
        )
    )

    assert decision.source == "interpolated"
    assert decision.cpu_ms == pytest.approx(expected_cpu)
    assert decision.gpu_ms == pytest.approx(expected_gpu)

    assert decision.speedup == pytest.approx(
        expected_cpu / expected_gpu
    )


def test_gpu_unavailable(profile):

    planner = AdaptivePlanner(
        profile,
        gpu_available=False,
    )

    decision = planner.plan("chain", 10_000_000)

    assert decision.backend == "cpu"
    assert decision.source == "fallback"
    assert decision.speedup is None


@pytest.mark.parametrize("size", [10, 20_000_000])
def test_outside_calibration(profile, size):

    decision = AdaptivePlanner(profile).plan(
        "chain", size
    )

    assert decision.backend == "cpu"
    assert decision.source == "fallback"


def test_decision_margin(profile):

    planner = AdaptivePlanner(
        profile,
        minimum_speedup=100,
    )

    decision = planner.plan("chain", 10_000_000)

    assert decision.backend == "cpu"
    assert decision.speedup > 1


@pytest.mark.parametrize(
    "size",
    [0, -1, 1.5, True],
)
def test_invalid_workload_size(profile, size):

    with pytest.raises(ValueError):

        AdaptivePlanner(profile).plan("add", size)


def test_invalid_operation(profile):

    with pytest.raises(ValueError):

        AdaptivePlanner(profile).plan("unknown", 1000)


@pytest.mark.parametrize(
    "margin",
    [0.5, float("nan"), float("inf")],
)
def test_invalid_margin(profile, margin):

    with pytest.raises(ValueError):

        AdaptivePlanner(
            profile,
            minimum_speedup=margin,
        )


def test_invalid_dtype(raw_report):

    raw_report["dtype"] = "float64"

    with pytest.raises(ValueError):
        PerformanceProfile(raw_report)


def test_duplicate_measurement(raw_report):

    raw_report["results"].append(
        copy.deepcopy(raw_report["results"][0])
    )

    with pytest.raises(ValueError):
        PerformanceProfile(raw_report)


def test_empty_profile(raw_report):

    raw_report["results"] = []

    with pytest.raises(ValueError):
        PerformanceProfile(raw_report)


def test_failed_measurement(raw_report):

    raw_report["results"][0]["opencl"]["status"] = "FAIL"

    with pytest.raises(ValueError):
        PerformanceProfile(raw_report)


@pytest.mark.parametrize(
    "value",
    [-1, 0, float("nan"), float("inf")],
)
def test_invalid_total_time(raw_report, value):

    raw_report["results"][0]["cpu"]["total_ms"] = value

    with pytest.raises(ValueError):
        PerformanceProfile(raw_report)


def test_invalid_shape(raw_report):

    raw_report["results"][0]["shape"] = [2, 3]

    with pytest.raises(ValueError):
        PerformanceProfile(raw_report)


def test_hardware_specific_decisions():

    rdna2 = AdaptivePlanner(
        PerformanceProfile.load(
            RESULTS / "680m-api-compute.json"
        )
    )

    rdna3 = AdaptivePlanner(
        PerformanceProfile.load(
            RESULTS / "rx7600-api-compute.json"
        )
    )

    assert rdna2.plan(
        "chain", 1_000_000
    ).backend == "cpu"

    assert rdna3.plan(
        "chain", 1_000_000
    ).backend == "opencl"

    assert rdna2.plan(
        "matmul", 2048
    ).backend == "cpu"

    assert rdna3.plan(
        "matmul", 2048
    ).backend == "opencl"


def test_small_gpu_advantage():

    profile = PerformanceProfile.load(
        RESULTS / "680m-api-compute.json"
    )

    decision = AdaptivePlanner(profile).plan(
        "add", 7_500_000
    )

    assert 1 < decision.speedup < 1.10
    assert decision.backend == "cpu"
    assert decision.source == "interpolated"