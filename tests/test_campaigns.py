"""Tests for cross-campaign performance analysis."""

import copy
import json

from dataclasses import asdict

import pytest

from cud4all import campaigns as camp
from cud4all.calibration import (
    VECTOR_SIZES,
    MATRIX_SIZES,
)
from cud4all.stability import analyze_samples


def make_timing(total, repeats=5):

    timing = {
        "upload_ms": total * 0.25,
        "compute_ms": total * 0.50,
        "download_ms": total * 0.25,
        "total_ms": total,
    }

    timing["samples_ms"] = {
        key: [value] * repeats
        for key, value in timing.items()
    }

    timing["stability"] = asdict(
        analyze_samples(
            timing["samples_ms"]["total_ms"]
        )
    )

    timing["max_abs_error"] = 0.0
    timing["status"] = "PASS"

    return timing


def make_report(day, cpu=20.0, gpu=10.0, repeats=5):

    report = {
        "calibration_schema_version": 2,
        "calibration_protocol": "api-fp32-v2",
        "hardware_fingerprint": "a" * 64,
        "created_at": (
            f"2026-11-{day:02d}T12:00:00+00:00"
        ),
        "seed": 42,
        "dtype": "float32",
        "platform": "Test OS",
        "processor": "Test CPU",
        "python": "3.12.10",
        "numpy": "2.5.5",
        "cud4all": "0.0.1",
        "repeats": repeats,
        "devices": {
            "cpu": "Test CPU",
            "opencl": "Test GPU",
        },
        "results": [],
    }

    for operation in (
        "add", "multiply", "chain", "matmul"
    ):

        sizes = (
            MATRIX_SIZES
            if operation == "matmul"
            else VECTOR_SIZES
        )

        for size in sizes:

            shape = (
                [size, size]
                if operation == "matmul"
                else [size]
            )

            report["results"].append({
                "operation": operation,
                "size": size,
                "shape": shape,
                "cpu": make_timing(cpu, repeats),
                "opencl": make_timing(gpu, repeats),
            })

    return report


@pytest.fixture
def local_hardware(monkeypatch):

    hardware = object()

    monkeypatch.setattr(
        camp,
        "inspect_hardware",
        lambda: hardware,
    )

    monkeypatch.setattr(
        camp,
        "is_compatible",
        lambda report, current: (
            current is hardware
            and report["hardware_fingerprint"]
            == "a" * 64
        ),
    )

    return hardware


@pytest.fixture
def reports(local_hardware):

    return [
        make_report(27, cpu=20.0, gpu=10.0),
        make_report(28, cpu=22.0, gpu=12.0),
        make_report(29, cpu=24.0, gpu=14.0),
    ]


def find(results, backend="opencl"):

    return next(
        row for row in results
        if row.operation == "add"
        and row.size == 1000
        and row.backend == backend
    )


def test_result_count(reports):

    assert len(camp.analyze_campaigns(reports)) == 48


def test_result_type(reports):

    row = find(camp.analyze_campaigns(reports))

    assert isinstance(row, camp.CampaignMetrics)


def test_campaign_count(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.campaign_count == 3


def test_campaign_medians(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.campaign_medians == (10.0, 12.0, 14.0)


def test_cpu_medians(reports):

    row = find(
        camp.analyze_campaigns(reports),
        "cpu",
    )

    assert row.campaign_medians == (20.0, 22.0, 24.0)


def test_median_of_medians(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.dispersion.median == 12.0


def test_inter_campaign_cv(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.dispersion.cv_percent == pytest.approx(
        2 / 12 * 100
    )


def test_worst_p95(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.worst_p95_ms == 14.0


def test_internal_cv(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.maximum_internal_cv_percent == 0.0


def test_worst_best_ratio(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.worst_best_ratio == pytest.approx(1.4)


def test_positive_drift(reports):

    row = find(camp.analyze_campaigns(reports))

    assert row.drift_percent == pytest.approx(40.0)


def test_negative_drift(local_hardware):

    reports = [
        make_report(27, gpu=20.0),
        make_report(28, gpu=10.0),
    ]

    row = find(camp.analyze_campaigns(reports))

    assert row.drift_percent == pytest.approx(-50.0)


def test_chronological_order(reports):

    forward = camp.analyze_campaigns(reports)

    reverse = camp.analyze_campaigns(
        list(reversed(reports))
    )

    assert forward == reverse


def test_input_not_modified(reports):

    original = copy.deepcopy(reports)

    camp.analyze_campaigns(reports)

    assert reports == original


def test_identical_performance(local_hardware):

    reports = [
        make_report(27),
        make_report(28),
        make_report(29),
    ]

    row = find(camp.analyze_campaigns(reports))

    assert row.dispersion.cv_percent == 0
    assert row.dispersion.classification == "stable"
    assert row.worst_best_ratio == 1
    assert row.drift_percent == 0


def test_two_campaigns(reports):

    row = find(
        camp.analyze_campaigns(reports[:2])
    )

    assert row.campaign_count == 2


def test_generator_input(reports):

    results = camp.analyze_campaigns(
        report for report in reports
    )

    assert len(results) == 48


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_campaigns(reports, count):

    with pytest.raises(ValueError):
        camp.analyze_campaigns(reports[:count])


def test_duplicate_timestamp(reports):

    reports[1]["created_at"] = reports[0]["created_at"]

    with pytest.raises(ValueError, match="Duplicate"):
        camp.analyze_campaigns(reports)


def test_duplicate_timezone_equivalent(reports):

    reports[1]["created_at"] = (
        "2026-11-27T13:00:00+01:00"
    )

    with pytest.raises(ValueError, match="Duplicate"):
        camp.analyze_campaigns(reports)


@pytest.mark.parametrize(
    "timestamp",
    ["invalid", None, 123, "2026-11-28T12:00:00"],
)
def test_invalid_timestamp(reports, timestamp):

    reports[1]["created_at"] = timestamp

    with pytest.raises(ValueError):
        camp.analyze_campaigns(reports)


def test_incompatible_hardware(reports):

    reports[1]["hardware_fingerprint"] = "b" * 64

    with pytest.raises(ValueError, match="Incompatible"):
        camp.analyze_campaigns(reports)


def test_v1_rejected(reports):

    reports[1]["calibration_schema_version"] = 1
    reports[1]["calibration_protocol"] = "api-fp32-v1"

    with pytest.raises(ValueError, match="Only V2"):
        camp.analyze_campaigns(reports)


def test_different_repeats(reports):

    reports[1] = make_report(28, repeats=10)

    with pytest.raises(ValueError, match="differ"):
        camp.analyze_campaigns(reports)


def test_different_seed(reports):

    reports[1]["seed"] = 99

    with pytest.raises(ValueError, match="differ"):
        camp.analyze_campaigns(reports)


@pytest.mark.parametrize(
    "seed",
    [None, True, -1, "42", 42.0],
)
def test_invalid_seed(reports, seed):

    reports[1]["seed"] = seed

    with pytest.raises(ValueError, match="seed"):
        camp.analyze_campaigns(reports)


def test_incomplete_campaign(reports):

    reports[1]["results"].pop()

    with pytest.raises(ValueError):
        camp.analyze_campaigns(reports)


def test_all_campaigns_incomplete(reports):

    for report in reports:
        report["results"].pop()

    with pytest.raises(ValueError):
        camp.analyze_campaigns(reports)


def test_corrupted_statistics(reports):

    reports[1]["results"][0]["cpu"]["stability"]["p95"] = 999

    with pytest.raises(ValueError):
        camp.analyze_campaigns(reports)


def test_load_campaigns(reports, tmp_path):

    paths = []

    for index, report in enumerate(reports):

        path = tmp_path / f"campaign-{index}.json"

        path.write_text(
            json.dumps(report),
            encoding="utf-8",
        )

        paths.append(path)

    assert camp.load_campaigns(paths) == (
        camp.analyze_campaigns(reports)
    )


def test_invalid_json(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ValueError):
        camp.load_campaigns([path])


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        camp.load_campaigns([
            tmp_path / "missing.json"
        ])


def test_single_hardware_inspection(
    reports, local_hardware, monkeypatch
):

    calls = []

    def inspect():
        calls.append(True)
        return local_hardware

    monkeypatch.setattr(
        camp,
        "inspect_hardware",
        inspect,
    )

    camp.analyze_campaigns(reports)

    assert len(calls) == 1