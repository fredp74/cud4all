"""Tests for the cross-architecture CLI."""

import json

from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest

from cud4all.architecture import ArchitectureComparison
from cud4all.cli import main


ARGS = [
    "compare",
    "--reference", "reference.json",
    "--candidate", "candidate.json",
]


@pytest.fixture
def comparison():
    return ArchitectureComparison(
        operation="add",
        size=1000,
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


def test_compare_json(comparison, capsys):
    with patch(
        "cud4all.architecture.compare_architectures",
        return_value=(comparison,),
    ):
        assert main(ARGS + ["--json"]) == 0

    captured = capsys.readouterr()

    assert captured.err == ""
    assert json.loads(captured.out) == [asdict(comparison)]


def test_compare_text(comparison, capsys):
    with patch(
        "cud4all.architecture.compare_architectures",
        return_value=(comparison,),
    ):
        assert main(ARGS) == 0

    captured = capsys.readouterr()

    assert captured.err == ""
    assert "Cross-Architecture Analytics" in captured.out
    assert "gfx1035" in captured.out
    assert "gfx1102" in captured.out
    assert "Workloads: 1" in captured.out
    assert "2.00x" in captured.out
    assert "0.75x" in captured.out
    assert "Median winners:" in captured.out
    assert "Worst P95 winners:" in captured.out
    assert "Offline analysis" in captured.out


def test_compare_paths(comparison):
    with patch(
        "cud4all.architecture.compare_architectures",
        return_value=(comparison,),
    ) as engine:
        assert main(ARGS) == 0

    engine.assert_called_once_with(
        Path("reference.json"),
        Path("candidate.json"),
    )


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("Missing bundle"),
        ValueError("Invalid bundle"),
        ValueError("Identical hardware fingerprints"),
        ValueError("Incompatible comparison"),
        ValueError("Payload digest mismatch"),
        PermissionError("Access denied"),
        RuntimeError("Analysis failed"),
    ],
)
@pytest.mark.parametrize("json_mode", [False, True])
def test_compare_error(error, json_mode, capsys):
    args = ARGS + (["--json"] if json_mode else [])

    with patch(
        "cud4all.architecture.compare_architectures",
        side_effect=error,
    ):
        assert main(args) == 1

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Comparison failed:" in captured.err
    assert str(error) in captured.err


@pytest.mark.parametrize("json_mode", [False, True])
def test_compare_interrupt(json_mode, capsys):
    args = ARGS + (["--json"] if json_mode else [])

    with patch(
        "cud4all.architecture.compare_architectures",
        side_effect=KeyboardInterrupt,
    ):
        assert main(args) == 130

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Comparison interrupted" in captured.err


@pytest.mark.parametrize(
    "args",
    [
        ["compare"],
        ["compare", "--reference", "reference.json"],
        ["compare", "--candidate", "candidate.json"],
        ARGS + ["--unknown"],
    ],
)
def test_compare_invalid_arguments(args):
    with pytest.raises(SystemExit) as exc:
        main(args)

    assert exc.value.code == 2


def test_compare_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["compare", "--help"])

    assert exc.value.code == 0

    output = capsys.readouterr().out

    assert "--reference" in output
    assert "--candidate" in output
    assert "--json" in output


def test_main_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0

    output = capsys.readouterr().out

    for command in (
        "doctor",
        "calibrate",
        "plan",
        "plan-stable",
        "compare",
    ):
        assert command in output