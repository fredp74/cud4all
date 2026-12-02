"""Tests for cross-architecture Red Edition reports."""

import hashlib
import sys
import xml.etree.ElementTree as ET

from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("matplotlib")

from PIL import Image
from cud4all.architecture import ArchitectureComparison

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "tools")
)

import generate_architecture_report as report


@pytest.fixture
def results():
    return tuple(
        ArchitectureComparison(
            operation=operation,
            size=size,
            reference_gpu="gfx1035",
            candidate_gpu="gfx1102",
            reference_median_ms=10.0,
            candidate_median_ms=5.0,
            median_ratio=2.0,
            reference_p95_ms=15.0,
            candidate_p95_ms=20.0,
            p95_ratio=0.75,
            reference_cv_percent=2.0,
            candidate_cv_percent=8.0,
            median_winner="candidate",
            p95_winner="reference",
        )
        for operation in report.OPERATIONS
        for size in (64, 128)
    )


def test_chart_catalog():
    assert set(report.CHARTS) == {
        "01_performance",
        "02_speedup",
        "03_latency_p95",
        "04_stability",
    }


def test_grouped(results):
    groups = report.grouped(results)

    assert len(groups) == 4
    assert sum(map(len, groups.values())) == 8


@pytest.mark.parametrize(
    "operation", ["add", "multiply", "chain", "matmul"]
)
def test_group_order(results, operation):
    groups = report.grouped(tuple(reversed(results)))

    assert [size for size, _ in groups[operation]] == [64, 128]

    assert all(
        row.operation == operation
        for _, row in groups[operation]
    )


def test_source_digest(tmp_path):
    path = tmp_path / "source.json"
    raw = b'{"test": true}'
    path.write_bytes(raw)

    assert report.source_digest(path) == (
        hashlib.sha256(raw).hexdigest()
    )


@pytest.fixture
def sources(tmp_path):
    reference = tmp_path / "reference.json"
    candidate = tmp_path / "candidate.json"

    reference.write_bytes(b"reference-original")
    candidate.write_bytes(b"candidate-original")

    return reference, candidate


def arguments(sources, output):
    reference, candidate = sources

    return [
        "generate_architecture_report.py",
        "--reference", str(reference),
        "--candidate", str(candidate),
        "--reference-label", "Radeon 680M",
        "--candidate-label", "Radeon RX 7600",
        "--output", str(output),
    ]


@pytest.fixture
def generated(tmp_path, sources, results):
    output = tmp_path / "report"

    with patch.object(
        sys, "argv", arguments(sources, output)
    ), patch.object(
        report, "compare_architectures",
        return_value=results,
    ):
        report.main()

    return output


@pytest.mark.parametrize("name", list(report.CHARTS))
def test_png(generated, name):
    path = generated / "charts" / f"{name}.png"

    with Image.open(path) as image:
        assert image.size == (3900, 2700)
        assert all(
            abs(v - 300) < 0.1
            for v in image.info["dpi"]
        )
        image.verify()


@pytest.mark.parametrize("name", list(report.CHARTS))
def test_svg(generated, name):
    path = generated / "charts" / f"{name}.svg"

    ns = "http://www.w3.org/2000/svg"
    root = ET.parse(path).getroot()

    assert root.tag == f"{{{ns}}}svg"

    logos = root.findall(f"{{{ns}}}svg")

    assert len(logos) == 1
    assert logos[0].attrib["viewBox"] == "0 0 280 85"


def test_file_count(generated):
    assert len([
        path for path in generated.rglob("*")
        if path.is_file()
    ]) == 9


def test_readme(generated):
    text = (generated / "README.md").read_text(
        encoding="utf-8"
    )

    assert "| Workloads | 8 |" in text
    assert "| Median wins | 0 | 8 | 0 |" in text
    assert "| Worst P95 wins | 8 | 0 | 0 |" in text
    assert "Detailed performance results" in text
    assert "Detailed stability results" in text
    assert "Methodology and limitations" in text
    assert "Source provenance" in text

    for name in report.CHARTS:
        assert f"charts/{name}.svg" in text
        assert f"charts/{name}.png" in text


def test_existing_output(tmp_path, sources):
    output = tmp_path / "existing"
    output.mkdir()

    with patch.object(
        sys, "argv", arguments(sources, output)
    ):
        with pytest.raises(SystemExit) as exc:
            report.main()

    assert exc.value.code == 2


def test_snapshot_provenance(tmp_path, sources, results):
    reference, candidate = sources
    output = tmp_path / "snapshot-report"

    expected = [
        report.source_digest(reference),
        report.source_digest(candidate),
    ]

    copies = []

    def analyze(left, right):
        copies.extend([left, right])

        assert left != reference
        assert right != candidate

        reference.write_bytes(b"reference-modified")
        candidate.write_bytes(b"candidate-modified")

        assert left.read_bytes() == b"reference-original"
        assert right.read_bytes() == b"candidate-original"

        return results

    with patch.object(
        sys, "argv", arguments(sources, output)
    ), patch.object(
        report, "compare_architectures",
        side_effect=analyze,
    ), patch.object(
        report, "comparison_chart"
    ), patch.object(
        report, "speedup_chart"
    ):
        report.main()

    text = (output / "README.md").read_text(
        encoding="utf-8"
    )

    for digest in expected:
        assert digest in text

    assert report.source_digest(reference) not in text
    assert report.source_digest(candidate) not in text

    assert len(copies) == 2
    assert all(not path.exists() for path in copies)


def test_snapshot_cleanup_on_failure(tmp_path, sources):
    output = tmp_path / "failed-report"
    copies = []

    def fail(left, right):
        copies.extend([left, right])
        raise ValueError("Invalid source bundle")

    with patch.object(
        sys, "argv", arguments(sources, output)
    ), patch.object(
        report, "compare_architectures",
        side_effect=fail,
    ):
        with pytest.raises(
            ValueError, match="Invalid source bundle"
        ):
            report.main()

    assert len(copies) == 2
    assert all(not path.exists() for path in copies)
    assert not output.exists()