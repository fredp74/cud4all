"""Tests for stability-aware workload planning."""

from dataclasses import replace

import pytest

from cud4all.campaigns import CampaignMetrics
from cud4all.stability import analyze_samples
from cud4all.stable_planner import (
    POLICIES,
    StabilityDecision,
    StabilityAwarePlanner,
)


def make_metric(
    backend,
    medians,
    p95,
    operation="matmul",
    size=2048,
):
    medians = tuple(medians)
    stats = analyze_samples(medians)

    return CampaignMetrics(
        operation=operation,
        size=size,
        backend=backend,
        campaign_count=len(medians),
        campaign_medians=medians,
        dispersion=stats,
        worst_p95_ms=p95,
        maximum_internal_cv_percent=10.0,
        worst_best_ratio=(
            stats.maximum / stats.minimum
        ),
        drift_percent=(
            medians[-1] / medians[0] - 1
        ) * 100,
    )


@pytest.fixture
def measurements():
    return (
        make_metric(
            "cpu", (48.0, 49.0, 50.0), 55.0
        ),
        make_metric(
            "opencl", (34.0, 22.0, 21.0), 58.0
        ),
    )


def test_default_policy(measurements):
    planner = StabilityAwarePlanner(measurements)
    assert planner.policy == "balanced"


def test_default_margin(measurements):
    planner = StabilityAwarePlanner(measurements)
    assert planner.minimum_speedup == 1.10


def test_decision_type(measurements):
    decision = StabilityAwarePlanner(
        measurements
    ).plan("matmul", 2048)

    assert isinstance(decision, StabilityDecision)


@pytest.mark.parametrize(
    "policy,backend,cpu,gpu",
    [
        ("performance", "opencl", 49.0, 22.0),
        ("balanced", "cpu", 49.0, 58.0),
        ("latency", "cpu", 55.0, 58.0),
    ],
)
def test_policy_decisions(
    measurements, policy, backend, cpu, gpu
):
    decision = StabilityAwarePlanner(
        measurements, policy=policy
    ).plan("matmul", 2048)

    assert decision.backend == backend
    assert decision.policy == policy
    assert decision.cpu_ms == cpu
    assert decision.gpu_ms == gpu
    assert decision.speedup == pytest.approx(cpu / gpu)
    assert decision.source == "campaigns"


@pytest.mark.parametrize("policy", POLICIES)
def test_strong_gpu_advantage(policy):
    measurements = (
        make_metric("cpu", (100, 101, 102), 120),
        make_metric("opencl", (20, 21, 22), 30),
    )

    decision = StabilityAwarePlanner(
        measurements, policy=policy
    ).plan("matmul", 2048)

    assert decision.backend == "opencl"


def test_latency_can_prefer_gpu():
    measurements = (
        make_metric("cpu", (10, 10, 10), 30),
        make_metric("opencl", (11, 11, 11), 15),
    )

    performance = StabilityAwarePlanner(
        measurements, policy="performance"
    ).plan("matmul", 2048)

    latency = StabilityAwarePlanner(
        measurements, policy="latency"
    ).plan("matmul", 2048)

    assert performance.backend == "cpu"
    assert latency.backend == "opencl"


def test_campaign_count(measurements):
    decision = StabilityAwarePlanner(
        measurements
    ).plan("matmul", 2048)

    assert decision.campaign_count == 3


def test_stability_metadata(measurements):
    decision = StabilityAwarePlanner(
        measurements
    ).plan("matmul", 2048)

    assert decision.cpu_stability == "stable"
    assert decision.gpu_stability == "unstable"

    assert decision.cpu_cv_percent == (
        measurements[0].dispersion.cv_percent
    )

    assert decision.gpu_cv_percent == (
        measurements[1].dispersion.cv_percent
    )


def test_custom_margin(measurements):
    decision = StabilityAwarePlanner(
        measurements,
        policy="performance",
        minimum_speedup=3.0,
    ).plan("matmul", 2048)

    assert decision.backend == "cpu"
    assert "below decision margin" in decision.reason


def test_exact_margin():
    measurements = (
        make_metric("cpu", (11, 11, 11), 11),
        make_metric("opencl", (10, 10, 10), 10),
    )

    decision = StabilityAwarePlanner(
        measurements,
        minimum_speedup=1.10,
    ).plan("matmul", 2048)

    assert decision.backend == "opencl"


def test_equal_cost_default_margin():
    measurements = (
        make_metric("cpu", (10, 10, 10), 10),
        make_metric("opencl", (10, 10, 10), 10),
    )

    decision = StabilityAwarePlanner(
        measurements
    ).plan("matmul", 2048)

    assert decision.backend == "cpu"


@pytest.mark.parametrize("policy", POLICIES)
def test_gpu_unavailable(measurements, policy):
    decision = StabilityAwarePlanner(
        measurements,
        policy=policy,
        gpu_available=False,
    ).plan("matmul", 2048)

    assert decision.backend == "cpu"
    assert decision.source == "fallback"
    assert decision.speedup is None
    assert decision.cpu_ms is None
    assert decision.gpu_ms is None
    assert decision.cpu_cv_percent is None
    assert decision.gpu_cv_percent is None
    assert decision.cpu_stability is None
    assert decision.gpu_stability is None
    assert "unavailable" in decision.reason


@pytest.mark.parametrize("size", [64, 1536, 4096])
def test_uncalibrated_size(measurements, size):
    decision = StabilityAwarePlanner(
        measurements
    ).plan("matmul", size)

    assert decision.backend == "cpu"
    assert decision.source == "fallback"
    assert decision.speedup is None


def test_uncalibrated_operation(measurements):
    decision = StabilityAwarePlanner(
        measurements
    ).plan("add", 1000)

    assert decision.source == "fallback"


@pytest.mark.parametrize(
    "size", [0, -1, True, 1.5, "2048", None]
)
def test_invalid_size(measurements, size):
    with pytest.raises(ValueError):
        StabilityAwarePlanner(
            measurements
        ).plan("matmul", size)


def test_invalid_operation(measurements):
    with pytest.raises(ValueError):
        StabilityAwarePlanner(
            measurements
        ).plan("unknown", 2048)


@pytest.mark.parametrize(
    "policy", ["unknown", "", None, True]
)
def test_invalid_policy(measurements, policy):
    with pytest.raises(ValueError):
        StabilityAwarePlanner(
            measurements, policy=policy
        )


@pytest.mark.parametrize(
    "margin",
    [0, 0.9, -1, True, "1.1", None,
     float("nan"), float("inf")],
)
def test_invalid_margin(measurements, margin):
    with pytest.raises(ValueError):
        StabilityAwarePlanner(
            measurements,
            minimum_speedup=margin,
        )


@pytest.mark.parametrize(
    "available", [0, 1, None, "False"]
)
def test_invalid_availability(measurements, available):
    with pytest.raises(ValueError):
        StabilityAwarePlanner(
            measurements,
            gpu_available=available,
        )


def test_empty_measurements():
    with pytest.raises(ValueError, match="Empty"):
        StabilityAwarePlanner([])


def test_invalid_measurement_type():
    with pytest.raises(TypeError):
        StabilityAwarePlanner([{}])


def test_duplicate_measurement(measurements):
    with pytest.raises(ValueError, match="Duplicate"):
        StabilityAwarePlanner(
            measurements + (measurements[0],)
        )


@pytest.mark.parametrize("index", [0, 1])
def test_missing_backend(measurements, index):
    with pytest.raises(ValueError, match="Missing"):
        StabilityAwarePlanner([measurements[index]])


def test_inconsistent_campaign_counts(measurements):
    gpu = make_metric(
        "opencl", (20, 21), 30
    )

    with pytest.raises(ValueError, match="counts"):
        StabilityAwarePlanner(
            [measurements[0], gpu]
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("operation", "unknown"),
        ("backend", "cuda"),
        ("size", 0),
        ("size", True),
        ("campaign_count", 1),
        ("campaign_count", True),
        ("campaign_count", 99),
        ("campaign_medians", (1.0, 2.0)),
        ("campaign_medians", [1.0, 2.0, 3.0]),
        ("campaign_medians", (1.0, 0.0, 3.0)),
        ("campaign_medians", (1.0, 2.0, float("nan"))),
        ("worst_p95_ms", 0),
        ("worst_p95_ms", 40),
        ("worst_p95_ms", float("inf")),
        ("worst_p95_ms", True),
        ("maximum_internal_cv_percent", -1),
        ("maximum_internal_cv_percent", float("nan")),
        ("worst_best_ratio", 99),
        ("drift_percent", 99),
    ],
)
def test_invalid_metric(measurements, field, value):
    invalid = replace(
        measurements[0], **{field: value}
    )

    with pytest.raises(ValueError):
        StabilityAwarePlanner(
            [invalid, measurements[1]]
        )


def test_corrupted_dispersion(measurements):
    stats = replace(
        measurements[0].dispersion,
        median=999.0,
    )

    invalid = replace(
        measurements[0], dispersion=stats
    )

    with pytest.raises(ValueError, match="statistics"):
        StabilityAwarePlanner(
            [invalid, measurements[1]]
        )


def test_generator_input(measurements):
    planner = StabilityAwarePlanner(
        row for row in measurements
    )

    assert planner.campaign_count == 3


def test_measurement_order(measurements):
    first = StabilityAwarePlanner(measurements)
    second = StabilityAwarePlanner(
        reversed(measurements)
    )

    assert first.plan("matmul", 2048) == (
        second.plan("matmul", 2048)
    )


def test_multiple_workloads(measurements):
    extra = (
        make_metric(
            "cpu", (100, 100, 100), 120,
            operation="chain", size=1000000,
        ),
        make_metric(
            "opencl", (20, 20, 20), 30,
            operation="chain", size=1000000,
        ),
    )

    planner = StabilityAwarePlanner(
        measurements + extra
    )

    assert planner.plan("matmul", 2048).backend == "cpu"
    assert planner.plan("chain", 1000000).backend == "opencl"


def test_repr(measurements):
    text = repr(StabilityAwarePlanner(measurements))

    assert "StabilityAwarePlanner" in text
    assert "balanced" in text
    assert "campaigns=3" in text