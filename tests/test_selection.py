"""Tests for deterministic OpenCL device selection."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from cud4all.hardware import (
    HardwareInfo,
    OpenCLDeviceInfo,
    SystemInfo,
)

from cud4all.selection import (
    select_device,
    describe_device,
    canonical_inventory,
)

from cud4all.calibration import is_compatible


@pytest.fixture
def native():
    return OpenCLDeviceInfo(
        platform_name="AMD Accelerated Parallel Processing",
        platform_vendor="Advanced Micro Devices, Inc.",
        platform_version="OpenCL 2.1 AMD-APP (3652.0)",
        name="gfx1035",
        vendor="Advanced Micro Devices, Inc.",
        vendor_id=0x1002,
        driver_version="3652.0 (PAL,LC)",
        opencl_version="OpenCL 2.0 AMD-APP (3652.0)",
        compute_units=6,
        clock_mhz=2200,
        global_memory=15482454016,
        max_allocation=9509363712,
        local_memory=65536,
        unified_memory=True,
        address_bits=64,
        max_workgroup=256,
    )


@pytest.fixture
def translated(native):
    return replace(
        native,
        platform_name="OpenCLOn12",
        platform_vendor="Microsoft",
        platform_version="OpenCL 3.0 D3D12 Implementation",
        name="AMD Radeon(TM) Graphics",
        vendor="Microsoft",
        driver_version="1.1.0",
        opencl_version="OpenCL 3.0 D3D12 Implementation",
        compute_units=1,
        clock_mhz=12,
        global_memory=14916679680,
        max_allocation=1073741824,
        local_memory=32768,
        max_workgroup=1024,
    )


@pytest.fixture
def hardware(native, translated):
    system = SystemInfo(
        operating_system="Test OS",
        architecture="AMD64",
        processor="Test CPU",
        logical_cpus=16,
        python="3.13.14",
        numpy="2.5.5",
        pyopencl="2026.1.5",
        cud4all="0.0.1",
    )

    return HardwareInfo(
        system=system,
        devices=(native, translated),
        opencl_status="available",
    )


@pytest.fixture
def report(hardware, native):
    return {
        "calibration_schema_version": 2,
        "calibration_protocol": "api-fp32-v2",
        "hardware_fingerprint": hardware.fingerprint,
        "hardware": hardware.to_dict(),
        "selected_gpu": native.name,
        "selected_gpu_identity": asdict(native),
    }


def test_single_native_device(native):
    assert select_device([native]) == native


def test_single_translated_device(translated):
    assert select_device([translated]) == translated


def test_native_preferred(native, translated):
    assert select_device(
        [native, translated]
    ) == native


def test_reverse_order(native, translated):
    assert select_device(
        [translated, native]
    ) == native


def test_generator_input(native, translated):
    devices = (
        device for device in [translated, native]
    )

    assert select_device(devices) == native


def test_same_vendor_id(native, translated):
    assert native.vendor_id == translated.vendor_id

    assert select_device(
        [translated, native]
    ) == native


def test_short_amd_vendor(native, translated):
    amd = replace(
        native,
        platform_vendor="AMD",
        vendor="AMD",
    )

    assert select_device(
        [translated, amd]
    ) == amd


def test_vendor_normalization(native, translated):
    amd = replace(
        native,
        platform_vendor=" AMD ",
        vendor="aMd",
    )

    assert select_device(
        [translated, amd]
    ) == amd


def test_native_preferred_over_nvidia(native):
    other = replace(
        native,
        vendor_id=0x10DE,
        vendor="NVIDIA",
        platform_vendor="NVIDIA",
        name="Test NVIDIA GPU",
    )

    assert select_device([other, native]) == native


def test_single_non_amd_gpu(native):
    other = replace(
        native,
        vendor_id=0x10DE,
        vendor="NVIDIA",
        platform_vendor="NVIDIA",
    )

    assert select_device([other]) == other


def test_amd_fallback(translated):
    other = replace(
        translated,
        vendor_id=0x8086,
        vendor="Intel",
        platform_vendor="Intel",
    )

    assert select_device(
        [other, translated]
    ) == translated


def test_no_gpu():
    with pytest.raises(RuntimeError, match="No OpenCL GPU"):
        select_device([])


def test_duplicate_native_gpu(native):
    with pytest.raises(RuntimeError, match="Ambiguous"):
        select_device([native, native])


def test_multiple_native_gpus(native):
    second = replace(native, name="gfx1102")

    with pytest.raises(RuntimeError, match="Ambiguous"):
        select_device([native, second])


def test_multiple_translated_gpus(translated):
    second = replace(translated, name="Other GPU")

    with pytest.raises(RuntimeError, match="Ambiguous"):
        select_device([translated, second])


def test_multiple_non_amd_gpus(native):
    first = replace(
        native,
        vendor_id=0x10DE,
        vendor="NVIDIA",
    )

    second = replace(
        native,
        vendor_id=0x8086,
        vendor="Intel",
    )

    with pytest.raises(RuntimeError, match="Ambiguous"):
        select_device([first, second])


def test_selection_does_not_modify_input(
    native, translated
):
    devices = [translated, native]
    original = devices.copy()

    select_device(devices)

    assert devices == original


def test_describe_device(native):
    raw = SimpleNamespace(
        platform=SimpleNamespace(
            name=native.platform_name,
            vendor=native.platform_vendor,
            version=native.platform_version,
        ),
        name=native.name,
        vendor=native.vendor,
        vendor_id=native.vendor_id,
        driver_version=native.driver_version,
        version=native.opencl_version,
        max_compute_units=native.compute_units,
        max_clock_frequency=native.clock_mhz,
        global_mem_size=native.global_memory,
        max_mem_alloc_size=native.max_allocation,
        local_mem_size=native.local_memory,
        host_unified_memory=native.unified_memory,
        address_bits=native.address_bits,
        max_work_group_size=native.max_workgroup,
    )

    assert describe_device(raw) == native


def test_canonical_inventory(hardware):
    first = hardware.to_dict()

    second = replace(
        hardware,
        devices=tuple(reversed(hardware.devices)),
    ).to_dict()

    assert canonical_inventory(first) == (
        canonical_inventory(second)
    )


def test_inventory_not_modified(hardware):
    inventory = hardware.to_dict()
    original = inventory["devices"].copy()

    canonical_inventory(inventory)

    assert inventory["devices"] == original


def test_fingerprint_order_independence(hardware):
    reverse = replace(
        hardware,
        devices=tuple(reversed(hardware.devices)),
    )

    assert hardware.fingerprint == reverse.fingerprint


def test_multi_device_compatibility(report, hardware):
    assert is_compatible(report, hardware)


def test_reordered_inventory_compatibility(
    report, hardware
):
    reverse = replace(
        hardware,
        devices=tuple(reversed(hardware.devices)),
    )

    assert is_compatible(report, reverse)


def test_reordered_report_compatibility(
    report, hardware
):
    report["hardware"]["devices"].reverse()

    assert is_compatible(report, hardware)


def test_missing_identity_multi_device(
    report, hardware
):
    del report["selected_gpu_identity"]

    assert not is_compatible(report, hardware)


def test_wrong_selected_name(report, hardware):
    report["selected_gpu"] = "wrong-gpu"

    assert not is_compatible(report, hardware)


def test_translated_identity_rejected(
    report, hardware, translated
):
    report["selected_gpu"] = translated.name
    report["selected_gpu_identity"] = asdict(translated)

    assert not is_compatible(report, hardware)


@pytest.mark.parametrize(
    "field,value",
    [
        ("driver_version", "invalid"),
        ("platform_vendor", "Microsoft"),
        ("vendor_id", 0x10DE),
        ("compute_units", 99),
        ("global_memory", 0),
        ("name", "wrong-gpu"),
    ],
)
def test_corrupted_identity(
    report, hardware, field, value
):
    report["selected_gpu_identity"][field] = value

    assert not is_compatible(report, hardware)


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_single_device(
    report, hardware, native, version
):
    single = replace(
        hardware, devices=(native,)
    )

    report["calibration_schema_version"] = version
    report["calibration_protocol"] = (
        f"api-fp32-v{version}"
    )

    report["hardware"] = single.to_dict()
    report["hardware_fingerprint"] = single.fingerprint

    del report["selected_gpu_identity"]

    assert is_compatible(report, single)


def test_changed_inventory(report, hardware, native):
    single = replace(
        hardware, devices=(native,)
    )

    assert not is_compatible(report, single)


def test_partial_inventory(report, hardware):
    partial = replace(
        hardware, opencl_status="partial"
    )

    assert not is_compatible(report, partial)


def test_ambiguous_inventory(report, hardware, native):
    ambiguous = replace(
        hardware,
        devices=(native, native),
    )

    report["hardware"] = ambiguous.to_dict()
    report["hardware_fingerprint"] = ambiguous.fingerprint

    assert not is_compatible(report, ambiguous)


@pytest.mark.parametrize(
    "value", [None, {}, [], "invalid"]
)
def test_invalid_inventory(report, hardware, value):
    report["hardware"] = value

    assert not is_compatible(report, hardware)


def test_invalid_fingerprint(report, hardware):
    report["hardware_fingerprint"] = "invalid"

    assert not is_compatible(report, hardware)