"""Tests for hardware inspection and fingerprint generation."""

import hashlib
import json
import sys

from dataclasses import replace

import pytest

from cud4all import hardware as hw


@pytest.fixture
def system():

    return hw.SystemInfo(
        operating_system="Test OS",
        architecture="AMD64",
        processor="Test CPU",
        logical_cpus=16,
        python="3.12.10",
        numpy="2.5.5",
        pyopencl="2026.1.5",
        cud4all="0.0.1",
    )


@pytest.fixture
def gpu():

    return hw.OpenCLDeviceInfo(
        platform_name="AMD Accelerated Parallel Processing",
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


@pytest.fixture
def hardware(system, gpu):

    return hw.HardwareInfo(
        system=system,
        devices=(gpu,),
        opencl_status="available",
    )


def test_system_metadata(system):

    assert system.architecture == "AMD64"
    assert system.logical_cpus == 16


def test_gpu_metadata(gpu):

    assert gpu.name == "gfx1102"
    assert gpu.vendor_id == 0x1002
    assert not gpu.unified_memory


def test_global_memory_conversion(gpu):

    assert gpu.global_memory_gib == 8.0


def test_max_allocation_conversion(gpu):

    assert gpu.max_allocation_gib == 6.0


def test_gpu_available(hardware):

    assert hardware.gpu_available


def test_gpu_unavailable(system):

    info = hw.HardwareInfo(
        system, (), "no_gpu"
    )

    assert not info.gpu_available


def test_serialization(hardware):

    data = hardware.to_dict()

    assert data["schema_version"] == 1
    assert data["devices"][0]["name"] == "gfx1102"
    assert data["opencl_status"] == "available"


def test_json_serialization(hardware):

    data = hardware.to_dict()

    assert json.loads(json.dumps(data)) == data


def test_fingerprint_format(hardware):

    fingerprint = hardware.fingerprint

    assert len(fingerprint) == 64

    assert all(
        char in "0123456789abcdef"
        for char in fingerprint
    )


def test_fingerprint_algorithm(hardware):

    payload = json.dumps(
        hardware.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    expected = hashlib.sha256(payload).hexdigest()

    assert hardware.fingerprint == expected


def test_fingerprint_reproducibility(hardware):

    second = replace(hardware)

    assert hardware.fingerprint == second.fingerprint


def test_device_order_independence(system, gpu):

    second_gpu = replace(
        gpu,
        name="gfx1035",
        unified_memory=True,
    )

    first = hw.HardwareInfo(
        system,
        (gpu, second_gpu),
        "available",
    )

    second = hw.HardwareInfo(
        system,
        (second_gpu, gpu),
        "available",
    )

    assert first.fingerprint == second.fingerprint


@pytest.mark.parametrize(
    "field,value",
    [
        ("driver_version", "9999.0"),
        ("name", "gfx1035"),
        ("global_memory", 16 * 1024**3),
        ("unified_memory", True),
        ("vendor_id", 0x10DE),
        ("compute_units", 32),
    ],
)
def test_gpu_changes_fingerprint(
    hardware, gpu, field, value
):

    modified_gpu = replace(
        gpu, **{field: value}
    )

    modified = replace(
        hardware,
        devices=(modified_gpu,),
    )

    assert modified.fingerprint != hardware.fingerprint


@pytest.mark.parametrize(
    "field,value",
    [
        ("processor", "Different CPU"),
        ("logical_cpus", 32),
        ("python", "3.13.14"),
        ("numpy", "2.6.0"),
        ("pyopencl", "2027.1"),
        ("operating_system", "Different OS"),
    ],
)
def test_system_changes_fingerprint(
    hardware, system, field, value
):

    modified_system = replace(
        system, **{field: value}
    )

    modified = replace(
        hardware,
        system=modified_system,
    )

    assert modified.fingerprint != hardware.fingerprint


def test_status_changes_fingerprint(hardware):

    modified = replace(
        hardware,
        opencl_status="partial",
    )

    assert modified.fingerprint != hardware.fingerprint


def test_missing_package():

    assert hw.package_version(
        "cud4all-nonexistent-test-package"
    ) is None


def test_cpu_only_inspection(monkeypatch, system):

    monkeypatch.setattr(
        hw,
        "inspect_system",
        lambda: system,
    )

    def unexpected_opencl():
        pytest.fail("OpenCL inspection must not run")

    monkeypatch.setattr(
        hw,
        "inspect_opencl",
        unexpected_opencl,
    )

    info = hw.inspect_hardware(
        include_opencl=False
    )

    assert info.system == system
    assert info.devices == ()
    assert info.opencl_status == "disabled"
    assert not info.gpu_available


def test_missing_opencl(monkeypatch):

    monkeypatch.setitem(
        sys.modules,
        "pyopencl",
        None,
    )

    devices, status = hw.inspect_opencl()

    assert devices == ()
    assert status == "not_available"


def test_hardware_inspection(
    monkeypatch, system, gpu
):

    monkeypatch.setattr(
        hw,
        "inspect_system",
        lambda: system,
    )

    monkeypatch.setattr(
        hw,
        "inspect_opencl",
        lambda: ((gpu,), "available"),
    )

    info = hw.inspect_hardware()

    assert info.system == system
    assert info.devices == (gpu,)
    assert info.gpu_available
    assert info.opencl_status == "available"


def test_real_system_inspection():

    info = hw.inspect_system()

    assert info.logical_cpus >= 1
    assert info.python
    assert info.operating_system
    assert info.architecture