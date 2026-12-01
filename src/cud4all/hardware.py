"""Local hardware and runtime identification."""

import hashlib
import json
import os
import platform

from dataclasses import asdict, dataclass
from importlib.metadata import version, PackageNotFoundError


def package_version(name):

    try:
        return version(name)
    except PackageNotFoundError:
        return None


@dataclass(frozen=True)
class SystemInfo:

    operating_system: str
    architecture: str
    processor: str
    logical_cpus: int
    python: str
    numpy: str | None
    pyopencl: str | None
    cud4all: str | None


@dataclass(frozen=True)
class OpenCLDeviceInfo:

    platform_name: str
    platform_vendor: str
    platform_version: str
    name: str
    vendor: str
    vendor_id: int
    driver_version: str
    opencl_version: str
    compute_units: int
    clock_mhz: int
    global_memory: int
    max_allocation: int
    local_memory: int
    unified_memory: bool
    address_bits: int
    max_workgroup: int

    @property
    def global_memory_gib(self):
        return self.global_memory / 1024**3

    @property
    def max_allocation_gib(self):
        return self.max_allocation / 1024**3


@dataclass(frozen=True)
class HardwareInfo:

    system: SystemInfo
    devices: tuple[OpenCLDeviceInfo, ...]
    opencl_status: str

    def to_dict(self):

        return {
            "schema_version": 1,
            "system": asdict(self.system),
            "devices": [
                asdict(device)
                for device in self.devices
            ],
            "opencl_status": self.opencl_status,
        }

    @property
    def fingerprint(self):

        payload = self.to_dict()

        payload["devices"] = sorted(
            payload["devices"],
            key=lambda item: json.dumps(
                item, sort_keys=True
            ),
        )

        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    @property
    def gpu_available(self):
        return bool(self.devices)


def inspect_system():

    return SystemInfo(
        operating_system=platform.platform(),
        architecture=platform.machine(),
        processor=platform.processor(),
        logical_cpus=os.cpu_count() or 1,
        python=platform.python_version(),
        numpy=package_version("numpy"),
        pyopencl=package_version("pyopencl"),
        cud4all=package_version("cud4all"),
    )


def inspect_opencl():

    try:
        import pyopencl as cl
    except ImportError:
        return (), "not_available"

    from .selection import describe_device

    devices = []
    errors = False

    try:
        platforms = cl.get_platforms()
    except cl.Error:
        return (), "enumeration_failed"

    for p in platforms:

        try:
            candidates = p.get_devices()
        except cl.Error:
            errors = True
            continue

        for d in candidates:

            try:

                if not d.type & cl.device_type.GPU:
                    continue

                devices.append(describe_device(d))

            except cl.Error:
                errors = True

    if devices:
        status = "partial" if errors else "available"
    else:
        status = (
            "enumeration_failed"
            if errors else "no_gpu"
        )

    return tuple(devices), status


def inspect_hardware(include_opencl=True):

    system = inspect_system()

    if include_opencl:
        devices, status = inspect_opencl()
    else:
        devices, status = (), "disabled"

    return HardwareInfo(
        system=system,
        devices=devices,
        opencl_status=status,
    )