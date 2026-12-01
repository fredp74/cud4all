"""Cross-campaign performance stability analysis."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json

from .calibration import (
    is_compatible,
    _validate_workloads,
)
from .hardware import inspect_hardware
from .profile import PerformanceProfile, OPERATIONS
from .stability import StabilityMetrics, analyze_samples


@dataclass(frozen=True)
class CampaignMetrics:
    operation: str
    size: int
    backend: str
    campaign_count: int
    campaign_medians: tuple
    dispersion: StabilityMetrics
    worst_p95_ms: float
    maximum_internal_cv_percent: float
    worst_best_ratio: float
    drift_percent: float


def analyze_campaigns(reports):
    """Compare V2 campaigns against current local hardware."""
    return _analyze_campaigns(reports, inspect_hardware)


def _analyze_campaigns(reports, hardware_provider):
    """Shared campaign analysis with an explicit hardware provider."""

    reports = list(reports)

    if len(reports) < 2:
        raise ValueError(
            "At least two campaigns are required"
        )

    hardware = hardware_provider()

    validated = []
    timestamps = set()
    reference = None

    for report in reports:

        if not is_compatible(report, hardware):
            raise ValueError(
                "Incompatible campaign hardware or protocol"
            )

        if (
            report.get("calibration_schema_version") != 2
            or report.get("calibration_protocol")
            != "api-fp32-v2"
        ):
            raise ValueError(
                "Only V2 campaigns are supported"
            )

        profile = PerformanceProfile(report)
        _validate_workloads(profile)

        seed = report.get("seed")

        if type(seed) is not int or seed < 0:
            raise ValueError("Invalid campaign seed")

        try:
            timestamp = datetime.fromisoformat(
                report["created_at"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid campaign timestamp"
            ) from exc

        if timestamp.utcoffset() is None:
            raise ValueError(
                "Campaign timestamp must include a timezone"
            )

        if timestamp in timestamps:
            raise ValueError(
                "Duplicate campaign timestamp"
            )

        timestamps.add(timestamp)

        workloads = tuple(
            (operation, row.size, row.shape)
            for operation in OPERATIONS
            for row in profile.measurements(operation)
        )

        signature = (
            report["hardware_fingerprint"],
            report.get("selected_gpu"),
            report["calibration_protocol"],
            profile.repeats,
            report["seed"],
            workloads,
        )

        if reference is None:
            reference = signature

        elif signature != reference:
            raise ValueError(
                "Campaign configurations differ"
            )

        validated.append((timestamp, profile))

    validated.sort(key=lambda item: item[0])

    profiles = [
        profile for _, profile in validated
    ]

    results = []

    for operation in OPERATIONS:

        for row in profiles[0].measurements(operation):

            for backend in ("cpu", "opencl"):

                timings = [
                    getattr(
                        profile.exact(operation, row.size),
                        backend,
                    )
                    for profile in profiles
                ]

                medians = tuple(
                    timing.total_ms
                    for timing in timings
                )

                dispersion = analyze_samples(medians)

                worst_p95 = max(
                    timing.stability.p95
                    for timing in timings
                )

                maximum_cv = max(
                    timing.stability.cv_percent
                    for timing in timings
                )

                drift = (
                    medians[-1] / medians[0] - 1
                ) * 100

                results.append(
                    CampaignMetrics(
                        operation=operation,
                        size=row.size,
                        backend=backend,
                        campaign_count=len(profiles),
                        campaign_medians=medians,
                        dispersion=dispersion,
                        worst_p95_ms=worst_p95,
                        maximum_internal_cv_percent=maximum_cv,
                        worst_best_ratio=(
                            dispersion.maximum
                            / dispersion.minimum
                        ),
                        drift_percent=drift,
                    )
                )

    return tuple(results)


def load_campaigns(paths):
    """Read JSON campaigns and analyze their stability."""

    reports = [
        json.loads(
            Path(path).read_text(
                encoding="utf-8-sig"
            )
        )
        for path in paths
    ]

    return analyze_campaigns(reports)