"""Tests for local calibration and profile compatibility."""

import copy
import json
from types import SimpleNamespace

import pytest

from cud4all import calibration as cal
from cud4all import hardware as hw


@pytest.fixture
def hardware():

    system = hw.SystemInfo(
        operating_system="Test OS",
        architecture="AMD64",
        processor="Test CPU",
        logical_cpus=16,
        python="3.12.10",
        numpy="2.5.5",
        pyopencl="2026.1.5",
        cud4all="0.0.1",
    )

    gpu = hw.OpenCLDeviceInfo(
        platform_name="Test OpenCL",
        platform_vendor="AMD",
        platform_version="OpenCL 2.1",
        name="gfx1102",
        vendor="AMD",
        vendor_id=0x1002,
        driver_version="3686.0",
        opencl_version="OpenCL 2.0",
        compute_units=16,
        clock_mhz=2356,
        global_memory=8 * 1024**3,
        max_allocation=6 * 1024**3,
        local_memory=32768,
        unified_memory=False,
        address_bits=64,
        max_workgroup=256,
    )

    return hw.HardwareInfo(
        system=system,
        devices=(gpu,),
        opencl_status="available",
    )


@pytest.fixture
def report(hardware):

    timing = {
        "upload_ms": 1.0,
        "compute_ms": 2.0,
        "download_ms": 1.0,
        "total_ms": 4.0,
        "max_abs_error": 0.0,
        "status": "PASS",
    }

    data = {
        "benchmark": "Cud4All API Performance",
        "calibration_schema_version": 1,
        "calibration_protocol": "api-fp32-v1",
        "created_at": "2026-11-30T00:00:00+00:00",
        "hardware_fingerprint": hardware.fingerprint,
        "hardware": hardware.to_dict(),
        "selected_gpu": "gfx1102",
        "platform": "Test OS",
        "processor": "Test CPU",
        "python": "3.12.10",
        "numpy": "2.5.5",
        "cud4all": "0.0.1",
        "repeats": 5,
        "seed": 42,
        "dtype": "float32",
        "devices": {
            "cpu": "NumPy CPU",
            "opencl": "gfx1102",
        },
        "results": [],
    }

    for operation in (
        "add", "multiply", "chain", "matmul"
    ):

        sizes = (
            cal.MATRIX_SIZES
            if operation == "matmul"
            else cal.VECTOR_SIZES
        )

        for size in sizes:

            shape = (
                [size, size]
                if operation == "matmul"
                else [size]
            )

            data["results"].append({
                "operation": operation,
                "size": size,
                "shape": shape,
                "cpu": copy.deepcopy(timing),
                "opencl": copy.deepcopy(timing),
                "speedup": 1.0,
                "winner": "CPU",
            })

    return data


@pytest.fixture
def local_hardware(monkeypatch, hardware):

    monkeypatch.setattr(
        hw,
        "inspect_hardware",
        lambda: hardware,
    )

    return hardware


def test_compatible_profile(report, hardware):

    assert cal.is_compatible(report, hardware)


@pytest.mark.parametrize(
    "field,value",
    [
        ("calibration_schema_version", 999),
        ("calibration_protocol", "unknown"),
        ("hardware_fingerprint", "invalid"),
        ("selected_gpu", "gfx1035"),
        ("hardware", {}),
    ],
)
def test_incompatible_metadata(
    report, hardware, field, value
):

    report[field] = value

    assert not cal.is_compatible(report, hardware)


def test_legacy_profile(report, hardware):

    del report["hardware_fingerprint"]

    assert not cal.is_compatible(report, hardware)


@pytest.mark.parametrize(
    "status",
    ["disabled", "no_gpu", "partial", "enumeration_failed"],
)
def test_unavailable_hardware(report, hardware, status):

    unavailable = hw.HardwareInfo(
        hardware.system,
        (),
        status,
    )

    assert not cal.is_compatible(report, unavailable)


def test_multiple_gpus(report, hardware):

    multiple = hw.HardwareInfo(
        hardware.system,
        hardware.devices * 2,
        "available",
    )

    assert not cal.is_compatible(report, multiple)


def test_save_and_load(report, local_hardware, tmp_path):

    path = tmp_path / "profile.json"

    assert cal.save_calibration(report, path) == path

    profile = cal.load_calibration(path)

    assert profile.count == 24
    assert profile.repeats == 5


def test_create_parent_directory(
    report, local_hardware, tmp_path
):

    path = tmp_path / "nested" / "profile.json"

    cal.save_calibration(report, path)

    assert path.is_file()


def test_no_overwrite(report, local_hardware, tmp_path):

    path = tmp_path / "profile.json"

    cal.save_calibration(report, path)

    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        cal.save_calibration(report, path)

    assert path.read_bytes() == original


def test_save_incompatible(
    report, local_hardware, tmp_path
):

    report["hardware_fingerprint"] = "invalid"

    path = tmp_path / "profile.json"

    with pytest.raises(ValueError):
        cal.save_calibration(report, path)

    assert not path.exists()


def test_load_incompatible(
    report, local_hardware, tmp_path
):

    report["hardware_fingerprint"] = "invalid"

    path = tmp_path / "profile.json"

    path.write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        cal.load_calibration(path)


def test_save_incomplete(
    report, local_hardware, tmp_path
):

    report["results"].pop()

    with pytest.raises(ValueError):
        cal.save_calibration(
            report,
            tmp_path / "profile.json",
        )


def test_load_incomplete(
    report, local_hardware, tmp_path
):

    report["results"].pop()

    path = tmp_path / "profile.json"

    path.write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        cal.load_calibration(path)


@pytest.mark.parametrize("mode", ["save", "load"])
def test_unexpected_workload(
    report, local_hardware, tmp_path, mode
):

    report["results"][0]["size"] = 999
    report["results"][0]["shape"] = [999]

    path = tmp_path / "profile.json"

    if mode == "save":

        with pytest.raises(ValueError):
            cal.save_calibration(report, path)

    else:

        path.write_text(
            json.dumps(report),
            encoding="utf-8",
        )

        with pytest.raises(ValueError):
            cal.load_calibration(path)


def test_invalid_json(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ValueError):
        cal.load_calibration(path)


@pytest.mark.parametrize(
    "repeats",
    [0, 1, -1, True, 1.5, "5", None],
)
def test_invalid_repeats(repeats):

    with pytest.raises(ValueError):
        cal.calibrate(repeats=repeats)


def test_calibration_without_gpu(monkeypatch, hardware):

    unavailable = hw.HardwareInfo(
        hardware.system,
        (),
        "no_gpu",
    )

    monkeypatch.setattr(
        hw,
        "inspect_hardware",
        lambda: unavailable,
    )

    with pytest.raises(RuntimeError):
        cal.calibrate()


def test_calibration_multiple_gpus(monkeypatch, hardware):

    multiple = hw.HardwareInfo(
        hardware.system,
        hardware.devices * 2,
        "available",
    )

    monkeypatch.setattr(
        hw,
        "inspect_hardware",
        lambda: multiple,
    )

    with pytest.raises(RuntimeError):
        cal.calibrate()


def test_selected_gpu_mismatch(
    monkeypatch, local_hardware
):

    import cud4all as ca

    selected = SimpleNamespace(
        name="wrong-gpu",
        vendor_id=0x1002,
        driver_version="3686.0",
        platform=SimpleNamespace(name="Test OpenCL"),
    )

    fake = SimpleNamespace(
        _backend=SimpleNamespace(device=selected)
    )

    monkeypatch.setattr(
        ca,
        "device",
        lambda backend: fake,
    )

    with pytest.raises(
        RuntimeError,
        match="Selected GPU differs",
    ):
        cal.calibrate()


@pytest.fixture
def report_v2(report):
    from dataclasses import asdict
    from cud4all.stability import analyze_samples

    report["calibration_schema_version"] = 2
    report["calibration_protocol"] = "api-fp32-v2"

    for row in report["results"]:
        for backend in ("cpu", "opencl"):
            timing = row[backend]

            timing["samples_ms"] = {
                key: [timing[key]] * report["repeats"]
                for key in (
                    "upload_ms",
                    "compute_ms",
                    "download_ms",
                    "total_ms",
                )
            }

            timing["stability"] = asdict(
                analyze_samples(
                    timing["samples_ms"]["total_ms"]
                )
            )

    return report


def test_v2_compatible(report_v2, hardware):
    assert cal.is_compatible(report_v2, hardware)


def test_v2_save_load(
    report_v2, local_hardware, tmp_path
):
    path = tmp_path / "v2.json"

    cal.save_calibration(report_v2, path)
    profile = cal.load_calibration(path)

    assert profile.schema_version == 2
    assert profile.protocol == "api-fp32-v2"
    assert profile.count == 24
    assert profile.repeats == 5


def test_v2_statistics(
    report_v2, local_hardware, tmp_path
):
    path = tmp_path / "v2.json"

    cal.save_calibration(report_v2, path)
    profile = cal.load_calibration(path)

    row = profile.exact("add", 1000)

    assert row.cpu.stability.count == 5
    assert row.cpu.stability.median == 4.0
    assert row.cpu.stability.cv_percent == 0
    assert row.opencl.stability.classification == "stable"


def test_v1_no_invented_statistics(
    report, local_hardware, tmp_path
):
    path = tmp_path / "v1.json"

    cal.save_calibration(report, path)
    profile = cal.load_calibration(path)

    assert profile.schema_version == 1
    assert profile.protocol == "api-fp32-v1"

    row = profile.exact("add", 1000)

    assert row.cpu.stability is None
    assert row.opencl.stability is None


@pytest.mark.parametrize(
    "version, protocol",
    [
        (1, "api-fp32-v2"),
        (2, "api-fp32-v1"),
        (3, "api-fp32-v3"),
        (True, "api-fp32-v1"),
        (2.0, "api-fp32-v2"),
    ],
)
def test_invalid_protocol_pair(
    report_v2, hardware, version, protocol
):
    report_v2["calibration_schema_version"] = version
    report_v2["calibration_protocol"] = protocol

    assert not cal.is_compatible(report_v2, hardware)


@pytest.mark.parametrize(
    "field",
    ["samples_ms", "stability"],
)
def test_v2_missing_fields(report_v2, field):
    from cud4all.profile import PerformanceProfile

    del report_v2["results"][0]["cpu"][field]

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), float("inf"), True, "4"],
)
def test_v2_invalid_sample(report_v2, value):
    from cud4all.profile import PerformanceProfile

    timing = report_v2["results"][0]["cpu"]
    timing["samples_ms"]["total_ms"][0] = value

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


def test_v2_zero_total(report_v2):
    from cud4all.profile import PerformanceProfile

    timing = report_v2["results"][0]["cpu"]
    timing["samples_ms"]["total_ms"][0] = 0

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


def test_v2_sample_count_mismatch(report_v2):
    from cud4all.profile import PerformanceProfile

    timing = report_v2["results"][0]["cpu"]
    timing["samples_ms"]["total_ms"].pop()

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


def test_v2_median_mismatch(report_v2):
    from cud4all.profile import PerformanceProfile

    report_v2["results"][0]["cpu"]["total_ms"] = 99

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


def test_v2_component_mismatch(report_v2):
    from cud4all.profile import PerformanceProfile

    timing = report_v2["results"][0]["cpu"]
    timing["samples_ms"]["upload_ms"][0] = 99

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


@pytest.mark.parametrize(
    "field, value",
    [
        ("count", 99),
        ("median", 99),
        ("cv_percent", 99),
        ("p95", 99),
        ("mad", 99),
        ("classification", "unstable"),
    ],
)
def test_v2_invalid_statistics(
    report_v2, field, value
):
    from cud4all.profile import PerformanceProfile

    timing = report_v2["results"][0]["cpu"]
    timing["stability"][field] = value

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


@pytest.mark.parametrize(
    "repeats",
    [1, True, 5.0],
)
def test_v2_invalid_repeat_count(report_v2, repeats):
    from cud4all.profile import PerformanceProfile

    report_v2["repeats"] = repeats

    with pytest.raises(ValueError):
        PerformanceProfile(report_v2)


def test_v2_invalid_save(
    report_v2, local_hardware, tmp_path
):
    path = tmp_path / "invalid-v2.json"

    report_v2["results"][0]["cpu"]["stability"]["p95"] = 999

    with pytest.raises(ValueError):
        cal.save_calibration(report_v2, path)

    assert not path.exists()
