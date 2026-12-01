"""Deterministic OpenCL device selection."""


def select_device(devices):
    """Select a GPU without relying on enumeration order."""

    devices = tuple(devices)

    if not devices:
        raise RuntimeError("No OpenCL GPU detected")

    native_amd = [
        device for device in devices
        if device.vendor_id == 0x1002
        and device.platform_vendor.strip().lower()
        in ("amd", "advanced micro devices, inc.")
        and device.vendor.strip().lower()
        in ("amd", "advanced micro devices, inc.")
    ]

    amd = [
        device for device in devices
        if device.vendor_id == 0x1002
    ]

    candidates = native_amd or amd or devices

    if len(candidates) != 1:
        raise RuntimeError(
            "Ambiguous OpenCL GPU selection"
        )

    return candidates[0]


def describe_device(device):
    """Extract the same identity used by hardware inspection."""

    from .hardware import OpenCLDeviceInfo

    platform = device.platform

    return OpenCLDeviceInfo(
        platform_name=platform.name,
        platform_vendor=platform.vendor,
        platform_version=platform.version,
        name=device.name,
        vendor=device.vendor,
        vendor_id=int(device.vendor_id),
        driver_version=device.driver_version,
        opencl_version=device.version,
        compute_units=int(device.max_compute_units),
        clock_mhz=int(device.max_clock_frequency),
        global_memory=int(device.global_mem_size),
        max_allocation=int(device.max_mem_alloc_size),
        local_memory=int(device.local_mem_size),
        unified_memory=bool(device.host_unified_memory),
        address_bits=int(device.address_bits),
        max_workgroup=int(device.max_work_group_size),
    )


def canonical_inventory(inventory):
    """Normalize device ordering without changing metadata."""

    import json

    return {
        **inventory,
        "devices": sorted(
            inventory["devices"],
            key=lambda item: json.dumps(
                item, sort_keys=True
            ),
        ),
    }
