"""Tests for the adaptive planner command-line interface."""

import json

import pytest

from cud4all import cli, calibration
from cud4all.profile import PerformanceProfile


@pytest.fixture
def planner_profile(monkeypatch):
    def timing(total):
        return {
            "upload_ms": total * 0.25,
            "compute_ms": total * 0.50,
            "download_ms": total * 0.25,
            "total_ms": total,
            "max_abs_error": 0.0,
            "status": "PASS",
        }

    results = []

    for size, cpu, gpu in [
        (1000, 1.0, 4.0),
        (1000000, 20.0, 10.0),
        (5000000, 100.0, 20.0),
    ]:
        results.append({
            "operation": "chain",
            "size": size,
            "shape": [size],
            "cpu": timing(cpu),
            "opencl": timing(gpu),
            "speedup": cpu / gpu,
            "winner": "GPU" if cpu > gpu else "CPU",
        })

    profile = PerformanceProfile({
        "platform": "TestOS",
        "processor": "TestCPU",
        "python": "3.12",
        "numpy": "2.0",
        "cud4all": "0.0.1",
        "devices": {
            "cpu": "TestCPU",
            "opencl": "TestGPU",
        },
        "dtype": "float32",
        "repeats": 5,
        "results": results,
    })

    monkeypatch.setattr(
        calibration,
        "load_calibration",
        lambda path: profile,
    )

    return profile


def arguments(size=1000):
    return [
        "plan",
        "--profile", "test-profile.json",
        "--operation", "chain",
        "--size", str(size),
    ]


def test_plan_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["plan", "--help"])

    assert exc.value.code == 0

    output = capsys.readouterr().out

    assert "--profile" in output
    assert "--operation" in output
    assert "--size" in output
    assert "--minimum-speedup" in output
    assert "--json" in output


@pytest.mark.parametrize(
    "missing",
    ["--profile", "--operation", "--size"],
)
def test_required_arguments(missing):
    args = arguments()
    index = args.index(missing)
    del args[index:index + 2]

    with pytest.raises(SystemExit) as exc:
        cli.main(args)

    assert exc.value.code == 2


@pytest.mark.parametrize(
    "size",
    ["0", "-1", "1.5", "abc", "True"],
)
def test_invalid_size(size):
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments(size))

    assert exc.value.code == 2


def test_invalid_operation():
    args = arguments()
    args[args.index("--operation") + 1] = "unknown"

    with pytest.raises(SystemExit) as exc:
        cli.main(args)

    assert exc.value.code == 2


def test_cpu_decision(planner_profile, capsys):
    assert cli.main(arguments(1000)) == 0

    output = capsys.readouterr().out

    assert "Backend: CPU" in output
    assert "Source: measured" in output
    assert "Planning only" in output


def test_gpu_decision(planner_profile, capsys):
    assert cli.main(arguments(5000000)) == 0

    output = capsys.readouterr().out

    assert "Backend: OPENCL" in output
    assert "Source: measured" in output
    assert "Speedup: 5.00x" in output


def test_interpolated_decision(
    planner_profile, capsys
):
    assert cli.main(arguments(3000000)) == 0

    output = capsys.readouterr().out

    assert "Backend: OPENCL" in output
    assert "Source: interpolated" in output
    assert "CPU: 60.000 ms" in output
    assert "GPU: 15.000 ms" in output
    assert "Speedup: 4.00x" in output


@pytest.mark.parametrize("size", [100, 20000000])
def test_fallback(planner_profile, size, capsys):
    assert cli.main(arguments(size)) == 0

    output = capsys.readouterr().out

    assert "Backend: CPU" in output
    assert "Source: fallback" in output


def test_json_output(planner_profile, capsys):
    assert cli.main(
        arguments(5000000) + ["--json"]
    ) == 0

    data = json.loads(capsys.readouterr().out)

    assert data["operation"] == "chain"
    assert data["size"] == 5000000
    assert data["backend"] == "opencl"
    assert data["source"] == "measured"
    assert data["cpu_ms"] == 100.0
    assert data["gpu_ms"] == 20.0
    assert data["speedup"] == 5.0


def test_fallback_json(planner_profile, capsys):
    assert cli.main(
        arguments(20000000) + ["--json"]
    ) == 0

    data = json.loads(capsys.readouterr().out)

    assert data["backend"] == "cpu"
    assert data["source"] == "fallback"
    assert data["cpu_ms"] is None
    assert data["gpu_ms"] is None
    assert data["speedup"] is None


def test_custom_margin(planner_profile, capsys):
    assert cli.main(
        arguments(1000000) +
        ["--minimum-speedup", "3.0"]
    ) == 0

    output = capsys.readouterr().out

    assert "Backend: CPU" in output
    assert "below decision margin" in output


@pytest.mark.parametrize(
    "margin",
    ["0", "0.9", "nan", "inf"],
)
def test_invalid_margin(
    planner_profile, margin, capsys
):
    assert cli.main(
        arguments() +
        ["--minimum-speedup", margin]
    ) == 1

    assert "Planning failed" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("Profile not found"),
        ValueError("Incompatible calibration"),
    ],
)
def test_profile_failure(
    monkeypatch, error, capsys
):
    def fail(path):
        raise error

    monkeypatch.setattr(
        calibration, "load_calibration", fail
    )

    assert cli.main(arguments()) == 1

    captured = capsys.readouterr()

    assert str(error) in captured.err
    assert not captured.out


def test_plan_interrupted(monkeypatch, capsys):
    def interrupt(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        calibration, "load_calibration", interrupt
    )

    assert cli.main(arguments()) == 130

    assert "Planning interrupted" in (
        capsys.readouterr().err
    )