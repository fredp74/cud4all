"""Statistical analysis of compute performance samples."""

import math
import statistics

from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class StabilityMetrics:
    count: int
    minimum: float
    maximum: float
    mean: float
    median: float
    stdev: float
    cv_percent: float
    mad: float
    p10: float
    p90: float
    p95: float
    classification: str


def _validate_samples(samples):
    values = []

    for sample in samples:
        if isinstance(sample, bool):
            raise ValueError("Invalid performance sample")

        if not isinstance(sample, Real):
            raise ValueError("Invalid performance sample")

        value = float(sample)

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                "Samples must be finite and positive"
            )

        values.append(value)

    if len(values) < 2:
        raise ValueError(
            "At least two samples are required"
        )

    return sorted(values)


def _percentile(values, percent):
    position = (len(values) - 1) * percent / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    fraction = position - lower

    return (
        values[lower]
        + fraction * (values[upper] - values[lower])
    )


def classify_stability(cv_percent):
    if isinstance(cv_percent, bool):
        raise ValueError("Invalid coefficient of variation")

    if not isinstance(cv_percent, Real):
        raise ValueError("Invalid coefficient of variation")

    if not math.isfinite(cv_percent) or cv_percent < 0:
        raise ValueError("Invalid coefficient of variation")

    if cv_percent <= 5.0:
        return "stable"

    if cv_percent <= 15.0:
        return "variable"

    return "unstable"


def analyze_samples(samples):
    values = _validate_samples(samples)

    mean = statistics.mean(values)
    median = statistics.median(values)
    stdev = statistics.stdev(values)

    cv_percent = stdev / mean * 100

    mad = statistics.median(
        abs(value - median)
        for value in values
    )

    return StabilityMetrics(
        count=len(values),
        minimum=values[0],
        maximum=values[-1],
        mean=mean,
        median=median,
        stdev=stdev,
        cv_percent=cv_percent,
        mad=mad,
        p10=_percentile(values, 10),
        p90=_percentile(values, 90),
        p95=_percentile(values, 95),
        classification=classify_stability(cv_percent),
    )