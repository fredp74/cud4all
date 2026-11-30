"""Tests for performance stability analysis."""

import math

import pytest

from cud4all.stability import (
    StabilityMetrics,
    analyze_samples,
    classify_stability,
)


def test_metrics_type():
    result = analyze_samples([10, 20, 30])

    assert isinstance(result, StabilityMetrics)


def test_sample_count():
    result = analyze_samples([10, 20, 30])

    assert result.count == 3


def test_minimum_maximum():
    result = analyze_samples([30, 10, 20])

    assert result.minimum == 10
    assert result.maximum == 30


def test_mean():
    result = analyze_samples([10, 20, 30])

    assert result.mean == pytest.approx(20)


def test_odd_median():
    result = analyze_samples([10, 20, 30])

    assert result.median == 20


def test_even_median():
    result = analyze_samples([10, 20, 30, 40])

    assert result.median == 25


def test_sample_standard_deviation():
    result = analyze_samples([10, 20, 30])

    assert result.stdev == pytest.approx(10)


def test_coefficient_of_variation():
    result = analyze_samples([10, 20, 30])

    assert result.cv_percent == pytest.approx(50)


def test_median_absolute_deviation():
    result = analyze_samples([10, 20, 30])

    assert result.mad == pytest.approx(10)


def test_percentiles():
    result = analyze_samples([10, 20, 30, 40, 50])

    assert result.p10 == pytest.approx(14)
    assert result.p90 == pytest.approx(46)
    assert result.p95 == pytest.approx(48)


def test_identical_samples():
    result = analyze_samples([20] * 5)

    assert result.stdev == 0
    assert result.cv_percent == 0
    assert result.mad == 0
    assert result.classification == "stable"


def test_stable_samples():
    result = analyze_samples([20, 21, 20, 19, 20])

    assert result.cv_percent == pytest.approx(
        3.5355339059
    )

    assert result.classification == "stable"


def test_variable_samples():
    result = analyze_samples([18, 19, 20, 21, 22])

    assert result.cv_percent == pytest.approx(
        7.9056941504
    )

    assert result.classification == "variable"


def test_unstable_samples():
    result = analyze_samples([10, 50, 20, 15, 55])

    assert result.median == 20
    assert result.cv_percent == pytest.approx(
        69.7216688778
    )

    assert result.classification == "unstable"


def test_outlier_detection():
    result = analyze_samples([20, 20, 20, 20, 100])

    assert result.median == 20
    assert result.mad == 0
    assert result.p95 == pytest.approx(84)
    assert result.cv_percent > 90
    assert result.classification == "unstable"


def test_two_samples():
    result = analyze_samples([10, 20])

    assert result.count == 2
    assert result.median == 15
    assert result.stdev == pytest.approx(
        math.sqrt(50)
    )


def test_order_independence():
    first = analyze_samples([10, 20, 30, 40])
    second = analyze_samples([40, 20, 10, 30])

    assert first == second


def test_input_not_modified():
    samples = [30, 10, 20]
    original = samples.copy()

    analyze_samples(samples)

    assert samples == original


def test_generator_input():
    result = analyze_samples(
        value for value in [10, 20, 30]
    )

    assert result.count == 3
    assert result.mean == 20


def test_scale_invariance():
    first = analyze_samples([10, 20, 30])
    second = analyze_samples([100, 200, 300])

    assert second.cv_percent == pytest.approx(
        first.cv_percent
    )

    assert second.median == pytest.approx(
        first.median * 10
    )

    assert second.classification == first.classification


@pytest.mark.parametrize(
    "cv, expected",
    [
        (0.0, "stable"),
        (4.999, "stable"),
        (5.0, "stable"),
        (5.001, "variable"),
        (15.0, "variable"),
        (15.001, "unstable"),
    ],
)
def test_classification_boundaries(cv, expected):
    assert classify_stability(cv) == expected


@pytest.mark.parametrize(
    "samples",
    [
        [],
        [10],
        [0, 10],
        [-1, 10],
        [float("nan"), 10],
        [float("inf"), 10],
        [float("-inf"), 10],
        ["10", 20],
        [True, 20],
    ],
)
def test_invalid_samples(samples):
    with pytest.raises(ValueError):
        analyze_samples(samples)


@pytest.mark.parametrize(
    "cv",
    [
        -1,
        float("nan"),
        float("inf"),
        "5",
        True,
    ],
)
def test_invalid_coefficient(cv):
    with pytest.raises(ValueError):
        classify_stability(cv)