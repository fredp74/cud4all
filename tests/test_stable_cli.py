import json
from pathlib import Path
from dataclasses import asdict

import pytest

from cud4all.cli import main
from cud4all.campaigns import CampaignMetrics
from cud4all.stability import analyze_samples
from cud4all.stable_planner import StabilityAwarePlanner


def make_metrics(backend, medians, p95):
    return CampaignMetrics(
        operation="chain",
        size=1000000,
        backend=backend,
        campaign_count=len(medians),
        campaign_medians=medians,
        dispersion=analyze_samples(medians),
        worst_p95_ms=p95,
        maximum_internal_cv_percent=5.0,
        worst_best_ratio=max(medians) / min(medians),
        drift_percent=(medians[-1] / medians[0] - 1) * 100,
    )


@pytest.fixture
def measurements():
    return (
        make_metrics("cpu", (9.0, 10.0, 11.0), 18.0),
        make_metrics("opencl", (11.0, 11.0, 11.0), 12.0),
    )


@pytest.fixture
def campaign_dir(tmp_path, monkeypatch, measurements):
    directory = tmp_path / "campaigns"
    directory.mkdir()

    for index in range(1, 4):
        (directory / f"campaign-{index}.json").write_text(
            "{}",
            encoding="utf-8",
        )

    monkeypatch.setattr(
        "cud4all.campaigns.load_campaigns",
        lambda paths: measurements,
    )

    return directory


def arguments(directory, *extra, size=1000000):
    return [
        "plan-stable",
        "--campaign-dir", str(directory),
        "--operation", "chain",
        "--size", str(size),
        *extra,
    ]


def read_json(capsys):
    captured = capsys.readouterr()
    assert captured.err == ""
    return json.loads(captured.out)


def test_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["plan-stable", "--help"])

    assert exc.value.code == 0
    output = capsys.readouterr().out

    for option in (
        "--campaign-dir",
        "--operation",
        "--size",
        "--policy",
        "--minimum-speedup",
        "--json",
    ):
        assert option in output


@pytest.mark.parametrize(
    "policy,backend",
    [
        ("performance", "cpu"),
        ("balanced", "cpu"),
        ("latency", "opencl"),
    ],
)
def test_policy(campaign_dir, capsys, policy, backend):
    assert main(arguments(
        campaign_dir, "--policy", policy, "--json"
    )) == 0

    result = read_json(capsys)

    assert result["policy"] == policy
    assert result["backend"] == backend
    assert result["source"] == "campaigns"
    assert result["campaign_count"] == 3


@pytest.mark.parametrize(
    "policy",
    ["performance", "balanced", "latency"],
)
def test_api_consistency(
    campaign_dir, measurements, capsys, policy
):
    expected = asdict(
        StabilityAwarePlanner(
            measurements, policy=policy
        ).plan("chain", 1000000)
    )

    assert main(arguments(
        campaign_dir, "--policy", policy, "--json"
    )) == 0

    assert read_json(capsys) == expected


def test_default_policy(campaign_dir, capsys):
    assert main(arguments(campaign_dir, "--json")) == 0
    assert read_json(capsys)["policy"] == "balanced"


@pytest.mark.parametrize(
    "margin,backend",
    [
        ("1.10", "opencl"),
        ("1.50", "opencl"),
        ("1.51", "cpu"),
        ("2.00", "cpu"),
    ],
)
def test_custom_margin(
    campaign_dir, capsys, margin, backend
):
    assert main(arguments(
        campaign_dir,
        "--policy", "latency",
        "--minimum-speedup", margin,
        "--json",
    )) == 0

    result = read_json(capsys)
    assert result["backend"] == backend


@pytest.mark.parametrize(
    "policy,cpu_label,gpu_label",
    [
        ("performance", "CPU median", "GPU median"),
        ("balanced", "CPU median", "GPU worst P95"),
        ("latency", "CPU worst P95", "GPU worst P95"),
    ],
)
def test_text_output(
    campaign_dir, capsys, policy, cpu_label, gpu_label
):
    assert main(arguments(
        campaign_dir, "--policy", policy
    )) == 0

    captured = capsys.readouterr()

    assert captured.err == ""
    assert cpu_label in captured.out
    assert gpu_label in captured.out
    assert "Policy score:" in captured.out
    assert "CPU stability:" in captured.out
    assert "GPU stability:" in captured.out
    assert "Planning only - no compute executed" in captured.out


@pytest.mark.parametrize(
    "policy",
    ["performance", "balanced", "latency"],
)
def test_uncalibrated_fallback(
    campaign_dir, capsys, policy
):
    assert main(arguments(
        campaign_dir,
        "--policy", policy,
        "--json",
        size=2000000,
    )) == 0

    result = read_json(capsys)

    assert result["backend"] == "cpu"
    assert result["source"] == "fallback"
    assert result["cpu_ms"] is None
    assert result["gpu_ms"] is None
    assert result["speedup"] is None


def test_missing_directory(tmp_path, capsys):
    assert main(arguments(
        tmp_path / "missing", "--json"
    )) == 1

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Invalid campaign directory" in captured.err


def test_path_is_file(tmp_path, capsys):
    path = tmp_path / "file.json"
    path.write_text("{}", encoding="utf-8")

    assert main(arguments(path)) == 1
    assert "Invalid campaign directory" in capsys.readouterr().err


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_campaigns(tmp_path, capsys, count):
    for index in range(count):
        (tmp_path / f"campaign-{index}.json").write_text(
            "{}", encoding="utf-8"
        )

    assert main(arguments(tmp_path)) == 1
    assert "At least two campaign files" in capsys.readouterr().err


def test_campaign_file_filter(
    campaign_dir, monkeypatch, measurements, capsys
):
    (campaign_dir / "SHA256SUMS.txt").write_text(
        "manifest", encoding="utf-8"
    )
    (campaign_dir / "unrelated.json").write_text(
        "{}", encoding="utf-8"
    )
    (campaign_dir / "campaign-directory.json").mkdir()

    received = []

    def loader(paths):
        received.extend(paths)
        return measurements

    monkeypatch.setattr(
        "cud4all.campaigns.load_campaigns", loader
    )

    assert main(arguments(campaign_dir, "--json")) == 0
    read_json(capsys)

    assert [path.name for path in received] == [
        "campaign-1.json",
        "campaign-2.json",
        "campaign-3.json",
    ]


def test_corrupted_json(tmp_path, capsys):
    for index in range(2):
        (tmp_path / f"campaign-{index}.json").write_text(
            "{invalid", encoding="utf-8"
        )

    assert main(arguments(tmp_path, "--json")) == 1

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Stable planning failed:" in captured.err


@pytest.mark.parametrize(
    "message",
    [
        "Incompatible hardware",
        "Invalid calibration protocol",
        "Duplicate campaign timestamp",
        "Invalid campaign measurements",
    ],
)
def test_loader_error(
    campaign_dir, monkeypatch, capsys, message
):
    def loader(paths):
        raise ValueError(message)

    monkeypatch.setattr(
        "cud4all.campaigns.load_campaigns", loader
    )

    assert main(arguments(campaign_dir, "--json")) == 1

    captured = capsys.readouterr()

    assert captured.out == ""
    assert message in captured.err


@pytest.mark.parametrize(
    "margin",
    ["0", "0.99", "nan", "inf"],
)
def test_invalid_margin(campaign_dir, capsys, margin):
    assert main(arguments(
        campaign_dir,
        "--minimum-speedup", margin,
        "--json",
    )) == 1

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Stable planning failed:" in captured.err


@pytest.mark.parametrize(
    "extra",
    [
        ["--policy", "unknown"],
        ["--operation", "unknown"],
        ["--size", "0"],
        ["--size", "-1"],
        ["--size", "1.5"],
        ["--minimum-speedup", "invalid"],
        ["--unknown-option"],
    ],
)
def test_invalid_arguments(campaign_dir, capsys, extra):
    with pytest.raises(SystemExit) as exc:
        main(arguments(campaign_dir, *extra))

    assert exc.value.code == 2
    assert capsys.readouterr().err


@pytest.mark.parametrize(
    "missing",
    ["--campaign-dir", "--operation", "--size"],
)
def test_required_arguments(campaign_dir, missing):
    args = arguments(campaign_dir)
    index = args.index(missing)
    del args[index:index + 2]

    with pytest.raises(SystemExit) as exc:
        main(args)

    assert exc.value.code == 2


def test_keyboard_interrupt(
    campaign_dir, monkeypatch, capsys
):
    def loader(paths):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "cud4all.campaigns.load_campaigns", loader
    )

    assert main(arguments(campaign_dir, "--json")) == 130

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Stable planning interrupted" in captured.err


def test_read_only(campaign_dir, capsys):
    before = {
        path.name: path.read_bytes()
        for path in campaign_dir.iterdir()
    }

    assert main(arguments(campaign_dir, "--json")) == 0
    read_json(capsys)

    after = {
        path.name: path.read_bytes()
        for path in campaign_dir.iterdir()
    }

    assert before == after
