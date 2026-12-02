"""Unit tests for cross-architecture analytics."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cud4all.architecture import (
    _winner,
    compare_architectures,
)


def report(gpu, fingerprint):
    return {
        "selected_gpu": gpu,
        "hardware_fingerprint": fingerprint,
        "calibration_protocol": "api-fp32-v2",
        "dtype": "float32",
        "seed": 42,
        "repeats": 15,
    }


def metric(median, p95, cv, operation="add",
           size=1000, backend="opencl"):
    return SimpleNamespace(
        operation=operation,
        size=size,
        backend=backend,
        dispersion=SimpleNamespace(
            median=median,
            cv_percent=cv,
        ),
        worst_p95_ms=p95,
    )


@pytest.fixture
def datasets():
    return {
        "reference": [report("gfx1035", "a")] * 3,
        "candidate": [report("gfx1102", "b")] * 3,
    }


def compare(datasets, left=None, right=None):
    if left is None:
        left = [metric(10, 15, 2)]

    if right is None:
        right = [metric(5, 20, 8)]

    with patch(
        "cud4all.architecture.load_portable_campaigns",
        side_effect=lambda path: datasets[path],
    ), patch(
        "cud4all.architecture.analyze_portable_campaigns",
        side_effect=[left, right],
    ):
        return compare_architectures(
            "reference", "candidate"
        )


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (1, 2, "reference"),
        (2, 1, "candidate"),
        (1, 1, "tie"),
    ],
)
def test_winner(a, b, expected):
    assert _winner(a, b) == expected


def test_comparison(datasets):
    result, = compare(datasets)

    assert result.operation == "add"
    assert result.size == 1000
    assert result.reference_gpu == "gfx1035"
    assert result.candidate_gpu == "gfx1102"

    assert result.reference_median_ms == 10
    assert result.candidate_median_ms == 5
    assert result.median_ratio == 2

    assert result.reference_p95_ms == 15
    assert result.candidate_p95_ms == 20
    assert result.p95_ratio == 0.75

    assert result.reference_cv_percent == 2
    assert result.candidate_cv_percent == 8

    assert result.median_winner == "candidate"
    assert result.p95_winner == "reference"


def test_tie(datasets):
    result, = compare(
        datasets,
        [metric(10, 15, 2)],
        [metric(10, 15, 3)],
    )

    assert result.median_ratio == 1
    assert result.p95_ratio == 1
    assert result.median_winner == "tie"
    assert result.p95_winner == "tie"


@pytest.mark.parametrize(
    "field,value",
    [
        ("calibration_protocol", "other"),
        ("dtype", "float64"),
        ("seed", 123),
        ("repeats", 20),
    ],
)
def test_incompatible_metadata(datasets, field, value):
    datasets["candidate"][0][field] = value

    with pytest.raises(ValueError, match=field):
        compare(datasets)


def test_identical_hardware(datasets):
    datasets["candidate"][0]["hardware_fingerprint"] = "a"

    with pytest.raises(ValueError, match="Identical hardware"):
        compare(datasets)


def test_campaign_count(datasets):
    datasets["candidate"].pop()

    with pytest.raises(ValueError, match="campaign counts"):
        compare(datasets)


def test_empty_workloads(datasets):
    with pytest.raises(ValueError, match="workload coverage"):
        compare(datasets, [], [])


def test_different_workloads(datasets):
    with pytest.raises(ValueError, match="workload coverage"):
        compare(
            datasets,
            [metric(10, 15, 2, size=1000)],
            [metric(5, 20, 8, size=2000)],
        )


def test_cpu_excluded(datasets):
    result = compare(
        datasets,
        [
            metric(10, 15, 2),
            metric(1, 2, 1, backend="cpu"),
        ],
        [
            metric(5, 20, 8),
            metric(1, 2, 1, backend="cpu"),
        ],
    )

    assert len(result) == 1
    assert result[0].median_ratio == 2


def test_deterministic_order(datasets):
    left = [
        metric(10, 15, 2, size=10000),
        metric(10, 15, 2, size=1000),
    ]

    right = [
        metric(5, 20, 8, size=1000),
        metric(5, 20, 8, size=10000),
    ]

    results = compare(datasets, left, right)

    assert isinstance(results, tuple)
    assert [r.size for r in results] == [1000, 10000]