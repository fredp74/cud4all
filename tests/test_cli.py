"""Tests for the Cud4All command-line interface."""

import json
from pathlib import Path

import pytest

from cud4all import cli
from cud4all import calibration


@pytest.fixture
def fake_report():
    return {
        "selected_gpu": "test-gpu",
        "calibration_protocol": "api-fp32-v1",
        "hardware_fingerprint": "a" * 64,
        "results": [
            {
                "operation": "add",
                "size": 1000,
                "cpu": {"total_ms": 2.0},
                "opencl": {"total_ms": 1.0},
                "speedup": 2.0,
                "winner": "GPU",
            }
        ],
    }


@pytest.fixture
def fake_engine(monkeypatch, fake_report):
    calls = []

    def calibrate(repeats=15, progress=None):
        calls.append(repeats)

        if progress is not None:
            for row in fake_report["results"]:
                progress(row)

        return fake_report

    def save(report, path):
        path = Path(path)
        path.write_text(
            json.dumps(report),
            encoding="utf-8",
        )
        return path

    monkeypatch.setattr(
        calibration, "calibrate", calibrate
    )

    monkeypatch.setattr(
        calibration, "save_calibration", save
    )

    return calls


def test_main_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])

    assert exc.value.code == 0

    output = capsys.readouterr().out

    assert "doctor" in output
    assert "calibrate" in output


def test_calibration_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["calibrate", "--help"])

    assert exc.value.code == 0

    output = capsys.readouterr().out

    assert "--output" in output
    assert "--repeats" in output


def test_missing_command():
    with pytest.raises(SystemExit) as exc:
        cli.main([])

    assert exc.value.code == 2


def test_unknown_command():
    with pytest.raises(SystemExit) as exc:
        cli.main(["unknown"])

    assert exc.value.code == 2


def test_missing_output():
    with pytest.raises(SystemExit) as exc:
        cli.main(["calibrate"])

    assert exc.value.code == 2


@pytest.mark.parametrize(
    "value",
    ["0", "1", "-1", "1.5", "abc", "True"],
)
def test_invalid_repeats(value, tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "calibrate",
            "--repeats", value,
            "--output", str(tmp_path / "profile.json"),
        ])

    assert exc.value.code == 2


def test_doctor_text(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "inventory",
        lambda: {"os": "TestOS"},
    )

    assert cli.main(["doctor"]) == 0

    output = capsys.readouterr().out

    assert "Cud4All Doctor" in output
    assert "os: TestOS" in output


def test_doctor_json(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "inventory",
        lambda: {"os": "TestOS"},
    )

    assert cli.main(["doctor", "--json"]) == 0

    output = capsys.readouterr().out

    assert json.loads(output) == {"os": "TestOS"}


def test_calibration_success(
    fake_engine, tmp_path, capsys
):
    path = tmp_path / "profile.json"

    assert cli.main([
        "calibrate",
        "--output", str(path),
    ]) == 0

    assert path.is_file()

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert report["selected_gpu"] == "test-gpu"

    output = capsys.readouterr().out

    assert "Calibration: SUCCESS" in output
    assert "test-gpu" in output
    assert "2.00x" in output


def test_default_repeats(fake_engine, tmp_path):
    assert cli.main([
        "calibrate",
        "--output", str(tmp_path / "profile.json"),
    ]) == 0

    assert fake_engine == [15]


def test_custom_repeats(fake_engine, tmp_path):
    assert cli.main([
        "calibrate",
        "--repeats", "10",
        "--output", str(tmp_path / "profile.json"),
    ]) == 0

    assert fake_engine == [10]


def test_no_overwrite(
    fake_engine, tmp_path, capsys
):
    path = tmp_path / "profile.json"
    path.write_text("original", encoding="utf-8")

    assert cli.main([
        "calibrate",
        "--output", str(path),
    ]) == 1

    assert path.read_text(
        encoding="utf-8"
    ) == "original"

    assert fake_engine == []

    assert "already exists" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("No OpenCL GPU"),
        ImportError("Missing dependency"),
    ],
)
def test_calibration_failure(
    error, monkeypatch, tmp_path, capsys
):
    def fail(**kwargs):
        raise error

    monkeypatch.setattr(
        calibration, "calibrate", fail
    )

    path = tmp_path / "profile.json"

    assert cli.main([
        "calibrate",
        "--output", str(path),
    ]) == 1

    assert not path.exists()

    assert str(error) in capsys.readouterr().err


def test_save_failure(
    fake_engine, monkeypatch, tmp_path, capsys
):
    def fail(report, path):
        raise OSError("Permission denied")

    monkeypatch.setattr(
        calibration, "save_calibration", fail
    )

    path = tmp_path / "profile.json"

    assert cli.main([
        "calibrate",
        "--output", str(path),
    ]) == 1

    assert not path.exists()

    captured = capsys.readouterr()

    assert "Permission denied" in captured.err
    assert "Calibration: SUCCESS" not in captured.out


def test_keyboard_interrupt(
    monkeypatch, tmp_path, capsys
):
    def interrupt(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        calibration, "calibrate", interrupt
    )

    path = tmp_path / "profile.json"

    assert cli.main([
        "calibrate",
        "--output", str(path),
    ]) == 130

    assert not path.exists()

    assert "Calibration interrupted" in (
        capsys.readouterr().err
    )