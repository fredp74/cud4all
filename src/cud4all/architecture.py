"""Cross-architecture campaign comparison."""

from dataclasses import dataclass

from .portable import (
    load_portable_campaigns,
    analyze_portable_campaigns,
)


@dataclass(frozen=True)
class ArchitectureComparison:
    operation: str
    size: int
    reference_gpu: str
    candidate_gpu: str
    reference_median_ms: float
    candidate_median_ms: float
    median_ratio: float
    reference_p95_ms: float
    candidate_p95_ms: float
    p95_ratio: float
    reference_cv_percent: float
    candidate_cv_percent: float
    median_winner: str
    p95_winner: str


def _winner(reference, candidate):
    if reference < candidate:
        return "reference"
    if candidate < reference:
        return "candidate"
    return "tie"


def compare_architectures(reference_path, candidate_path):
    """Compare two portable GPU campaign collections."""

    reference = load_portable_campaigns(reference_path)
    candidate = load_portable_campaigns(candidate_path)

    a = reference[0]
    b = candidate[0]

    if a["hardware_fingerprint"] == b["hardware_fingerprint"]:
        raise ValueError("Identical hardware fingerprints")

    for field in (
        "calibration_protocol",
        "dtype",
        "seed",
        "repeats",
    ):
        if a[field] != b[field]:
            raise ValueError(f"Incompatible comparison: {field}")

    if len(reference) != len(candidate):
        raise ValueError("Different campaign counts")

    left = {
        (m.operation, m.size): m
        for m in analyze_portable_campaigns(reference)
        if m.backend == "opencl"
    }

    right = {
        (m.operation, m.size): m
        for m in analyze_portable_campaigns(candidate)
        if m.backend == "opencl"
    }

    if not left or left.keys() != right.keys():
        raise ValueError("Incompatible workload coverage")

    results = []

    for operation, size in sorted(left):
        x = left[(operation, size)]
        y = right[(operation, size)]

        xm = x.dispersion.median
        ym = y.dispersion.median

        xp = x.worst_p95_ms
        yp = y.worst_p95_ms

        results.append(
            ArchitectureComparison(
                operation=operation,
                size=size,
                reference_gpu=a["selected_gpu"],
                candidate_gpu=b["selected_gpu"],
                reference_median_ms=xm,
                candidate_median_ms=ym,
                median_ratio=xm / ym,
                reference_p95_ms=xp,
                candidate_p95_ms=yp,
                p95_ratio=xp / yp,
                reference_cv_percent=x.dispersion.cv_percent,
                candidate_cv_percent=y.dispersion.cv_percent,
                median_winner=_winner(xm, ym),
                p95_winner=_winner(xp, yp),
            )
        )

    return tuple(results)