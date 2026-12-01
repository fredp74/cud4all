"""Tests for Ignition campaign report generation."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("matplotlib")

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import generate_campaign_report as report


@pytest.mark.parametrize(
    "operation,size,expected",
    [
        ("add", 1, "1"),
        ("add", 1000, "1K"),
        ("add", 10000, "10K"),
        ("add", 100000, "100K"),
        ("multiply", 1000000, "1M"),
        ("multiply", 5000000, "5M"),
        ("chain", 10000000, "10M"),
        ("matmul", 64, "64"),
        ("matmul", 1024, "1024"),
        ("matmul", 2048, "2048"),
    ],
)
def test_size_label(operation, size, expected):
    assert report.size_label(operation, size) == expected


def make_metric(operation, size, backend):
    median = 10.0 if backend == "cpu" else 4.0

    return SimpleNamespace(
        operation=operation,
        size=size,
        backend=backend,
        campaign_count=3,
        campaign_medians=(
            median * 0.99,
            median,
            median * 1.01,
        ),
        dispersion=SimpleNamespace(
            median=median,
            cv_percent=1.0,
        ),
        worst_p95_ms=median * 1.2,
        maximum_internal_cv_percent=2.0,
    )


@pytest.fixture
def groups():
    metrics = [
        make_metric(operation, size, backend)
        for operation in report.OPERATIONS
        for size in (2048, 1024)
        for backend in ("cpu", "opencl")
    ]

    return report.grouped(metrics)


@pytest.fixture
def decisions(groups):
    return {
        (policy, operation, size): SimpleNamespace(
            backend="opencl",
            speedup=2.5,
        )
        for policy in report.POLICIES
        for operation, rows in groups.items()
        for size, _, _ in rows
    }


def test_grouped_operations(groups):
    assert set(groups) == set(report.OPERATIONS)


def test_grouped_sizes_sorted(groups):
    for rows in groups.values():
        assert [row[0] for row in rows] == [1024, 2048]


def test_grouped_backend_order(groups):
    for rows in groups.values():
        for _, cpu, gpu in rows:
            assert cpu.backend == "cpu"
            assert gpu.backend == "opencl"


def test_chart_catalog():
    assert len(report.CHARTS) == 6
    assert len(set(report.CHARTS.values())) == 6


def test_decision_margin():
    assert report.MARGIN == 1.10


@pytest.mark.parametrize("panels", [True, False])
def test_figure_dimensions(panels):
    fig, axes = report.create_figure(
        "Test title",
        "Test subtitle",
        panels=panels,
    )

    try:
        expected = (13, 9) if panels else (13, 10)
        assert tuple(fig.get_size_inches()) == expected

        if panels:
            assert len(axes) == 4
    finally:
        report.plt.close(fig)


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    directory = tmp_path_factory.mktemp("campaign_charts")

    metrics = [
        make_metric(operation, size, backend)
        for operation in report.OPERATIONS
        for size in (1024, 2048)
        for backend in ("cpu", "opencl")
    ]

    grouped = report.grouped(metrics)

    planned = {
        (policy, operation, size): SimpleNamespace(
            backend="opencl",
            speedup=2.5,
        )
        for policy in report.POLICIES
        for operation, rows in grouped.items()
        for size, _, _ in rows
    }

    report.comparison_chart(
        grouped, "Synthetic GPU", directory,
        "01_performance", "Performance", "Synthetic data",
        lambda m: m.dispersion.median,
        "Total time (ms, log scale)",
        logarithmic=True,
    )

    report.speedup_chart(
        grouped, "Synthetic GPU", directory
    )

    report.comparison_chart(
        grouped, "Synthetic GPU", directory,
        "03_latency_p95", "Latency", "Synthetic data",
        lambda m: m.worst_p95_ms,
        "Total time (ms, log scale)",
        logarithmic=True,
    )

    report.stability_chart(
        grouped, "Synthetic GPU", directory
    )

    report.dispersion_chart(
        grouped, "Synthetic GPU", directory
    )

    report.policy_chart(
        grouped, planned, "Synthetic GPU", directory
    )

    return directory


@pytest.mark.parametrize("name", list(report.CHARTS))
def test_png_export(exports, name):
    path = exports / f"{name}.png"

    assert path.is_file()

    with Image.open(path) as image:
        expected = (
            (3900, 3000)
            if name == "06_policy_matrix"
            else (3900, 2700)
        )

        assert image.format == "PNG"
        assert image.size == expected
        assert all(
            abs(d - 300) < 0.1
            for d in image.info.get("dpi", (0, 0))
        )

        image.verify()


@pytest.mark.parametrize("name", list(report.CHARTS))
def test_svg_export(exports, name):
    path = exports / f"{name}.svg"

    assert path.is_file()

    namespace = "{http://www.w3.org/2000/svg}"
    root = ET.parse(path).getroot()

    assert root.tag == namespace + "svg"

    logos = list(root.iter(namespace + "svg"))

    assert len(logos) == 2
    assert logos[1].get("viewBox") == "0 0 280 85"


def test_export_file_count(exports):
    assert len(list(exports.glob("*.png"))) == 6
    assert len(list(exports.glob("*.svg"))) == 6


def test_markdown_report(tmp_path, groups, decisions):
    first = {
        "selected_gpu": "synthetic-gpu",
        "calibration_protocol": "api-fp32-v2",
        "dtype": "float32",
        "repeats": 15,
        "python": "3.13",
        "numpy": "2.5",
        "hardware_fingerprint": "a" * 64,
    }

    reports = [first.copy() for _ in range(3)]

    hashes = [
        (f"campaign-{i}.json", str(i) * 64)
        for i in range(1, 4)
    ]

    report.markdown_report(
        reports,
        hashes,
        groups,
        decisions,
        "Synthetic GPU",
        tmp_path,
    )

    text = (tmp_path / "README.md").read_text(
        encoding="utf-8"
    )

    assert "Synthetic GPU" in text
    assert "| Campaigns | 3 |" in text
    assert "| Workloads | 8 |" in text
    assert "| Timed repetitions | 720 |" in text
    assert "| Raw timing values | 2,880 |" in text
    assert "Methodology and limitations" in text
    assert "Source provenance" in text
    assert "not measured speedups" in text
    assert "a" * 64 in text

    for policy in report.POLICIES:
        assert f"| {policy} | 0 | 8 |" in text

    for name in report.CHARTS:
        assert f"charts/{name}.png" in text
        assert f"charts/{name}.svg" in text

    for name, digest in hashes:
        assert name in text
        assert digest in text


def test_cli_rejects_missing_campaigns(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_campaign_report.py",
            "--campaign-dir", str(tmp_path),
            "--gpu", "Synthetic GPU",
            "--output", str(tmp_path / "output"),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        report.main()

    assert exc.value.code == 2
    assert "At least two campaign files" in (
        capsys.readouterr().err
    )

    assert not (tmp_path / "output").exists()


def test_cli_rejects_existing_output(
    tmp_path, monkeypatch, capsys
):
    for i in (1, 2):
        (tmp_path / f"campaign-{i}.json").write_text(
            "{}", encoding="utf-8"
        )

    output = tmp_path / "output"
    output.mkdir()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_campaign_report.py",
            "--campaign-dir", str(tmp_path),
            "--gpu", "Synthetic GPU",
            "--output", str(output),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        report.main()

    assert exc.value.code == 2
    assert "Output directory already exists" in (
        capsys.readouterr().err
    )
