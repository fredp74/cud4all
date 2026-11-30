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
    [0, -1, True, 1.5, "5", None],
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