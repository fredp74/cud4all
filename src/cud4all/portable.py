"""Offline validation of historical campaign hardware."""

from dataclasses import fields

from .hardware import (
    HardwareInfo,
    SystemInfo,
    OpenCLDeviceInfo,
)


def _restore_record(cls, data):
    """Restore a strictly typed hardware record."""

    if type(data) is not dict:
        raise ValueError("Invalid hardware record")

    expected = {field.name for field in fields(cls)}

    if set(data) != expected:
        raise ValueError("Invalid hardware record fields")

    for field in fields(cls):
        value = data[field.name]
        annotation = field.type

        if annotation == (str | None):
            valid = value is None or type(value) is str
        else:
            valid = type(value) is annotation

        if not valid:
            raise ValueError(
                f"Invalid hardware field: {field.name}"
            )

        if type(value) is int and value < 0:
            raise ValueError(
                f"Negative hardware field: {field.name}"
            )

    return cls(**data)


def restore_hardware(inventory, fingerprint):
    """Validate recorded hardware without local inspection."""

    if type(inventory) is not dict:
        raise ValueError("Invalid hardware inventory")

    expected = {
        "schema_version",
        "system",
        "devices",
        "opencl_status",
    }

    if set(inventory) != expected:
        raise ValueError("Invalid hardware inventory fields")

    if (
        type(inventory["schema_version"]) is not int
        or inventory["schema_version"] != 1
    ):
        raise ValueError("Unsupported hardware schema")

    if inventory["opencl_status"] != "available":
        raise ValueError("Complete OpenCL inventory required")

    if (
        type(inventory["devices"]) is not list
        or not inventory["devices"]
    ):
        raise ValueError("Recorded GPU inventory required")

    system = _restore_record(
        SystemInfo, inventory["system"]
    )

    devices = tuple(
        _restore_record(OpenCLDeviceInfo, device)
        for device in inventory["devices"]
    )

    hardware = HardwareInfo(
        system=system,
        devices=devices,
        opencl_status="available",
    )

    if hardware.fingerprint != fingerprint:
        raise ValueError("Hardware fingerprint mismatch")

    return hardware


def analyze_portable_campaigns(reports):
    """Analyze historical V2 campaigns without local hardware."""

    from .campaigns import _analyze_campaigns

    reports = list(reports)

    if len(reports) < 2:
        raise ValueError("At least two campaigns are required")

    for report in reports:
        if type(report) is not dict:
            raise ValueError("Invalid campaign record")

        restore_hardware(
            report.get("hardware"),
            report.get("hardware_fingerprint"),
        )

    hardware = restore_hardware(
        reports[0]["hardware"],
        reports[0]["hardware_fingerprint"],
    )

    return _analyze_campaigns(
        reports,
        lambda: hardware,
    )



PORTABLE_SCHEMA_VERSION = 1


def _strict_json_loads(text):
    """Reject duplicate keys and non-finite JSON constants."""

    import json
    import math

    def unique_keys(pairs):
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")

            result[key] = value

        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    def finite_float(value):
        number = float(value)

        if not math.isfinite(number):
            raise ValueError("Non-finite JSON number")

        return number

    return json.loads(
        text,
        object_pairs_hook=unique_keys,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def _payload_digest(payload):
    """Compute a deterministic digest of portable content."""

    import hashlib
    import json

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def _atomic_write(output, content):
    """Publish a complete file without replacing an existing file."""

    import os
    import tempfile

    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = stream.name

            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        os.link(temporary, output)

    finally:
        if temporary is not None:
            os.unlink(temporary)


def export_portable_campaigns(paths, output):
    """Export validated historical campaigns without overwriting."""

    import hashlib
    import json
    from pathlib import Path

    paths = sorted(Path(path) for path in paths)
    output = Path(output)

    if output.exists():
        raise FileExistsError(output)

    if len(paths) < 2:
        raise ValueError("At least two campaigns are required")

    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Duplicate campaign filenames")

    reports = []
    sources = []

    for path in paths:
        raw = path.read_bytes()
        report = _strict_json_loads(raw.decode("utf-8-sig"))

        reports.append(report)

        sources.append({
            "filename": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        })

    analyze_portable_campaigns(reports)

    payload = {
        "schema_version": PORTABLE_SCHEMA_VERSION,
        "format": "cud4all-portable-campaigns",
        "hardware_fingerprint": reports[0]["hardware_fingerprint"],
        "hardware": reports[0]["hardware"],
        "campaigns": reports,
        "source_sha256": sources,
    }

    document = {
        **payload,
        "payload_sha256": _payload_digest(payload),
    }

    encoded = json.dumps(
        document,
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    _atomic_write(output, encoded + "\n")

    return output



def load_portable_campaigns(path):
    """Load and validate a portable historical campaign bundle."""

    import hmac
    import re
    from pathlib import Path

    document = _strict_json_loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

    expected = {
        "schema_version",
        "format",
        "hardware_fingerprint",
        "hardware",
        "campaigns",
        "source_sha256",
        "payload_sha256",
    }

    if type(document) is not dict or set(document) != expected:
        raise ValueError("Invalid portable document")

    if (
        type(document["schema_version"]) is not int
        or document["schema_version"] != PORTABLE_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported portable schema")

    if document["format"] != "cud4all-portable-campaigns":
        raise ValueError("Invalid portable format")

    digest = document.pop("payload_sha256")

    def valid_digest(value):
        return (
            type(value) is str
            and re.fullmatch(r"[a-f0-9]{64}", value) is not None
        )

    if not valid_digest(digest):
        raise ValueError("Invalid payload digest")

    if not hmac.compare_digest(
        digest, _payload_digest(document)
    ):
        raise ValueError("Payload SHA256 mismatch")

    hardware = restore_hardware(
        document["hardware"],
        document["hardware_fingerprint"],
    )

    reports = document["campaigns"]
    sources = document["source_sha256"]

    if type(reports) is not list or len(reports) < 2:
        raise ValueError("Invalid campaign collection")

    if type(sources) is not list or len(sources) != len(reports):
        raise ValueError("Invalid source provenance")

    filenames = set()

    for source in sources:
        if (
            type(source) is not dict
            or set(source) != {"filename", "sha256"}
        ):
            raise ValueError("Invalid source record")

        name = source["filename"]

        if (
            type(name) is not str
            or not name
            or "/" in name
            or "\\" in name
            or ":" in name
            or name in (".", "..")
            or name in filenames
        ):
            raise ValueError("Invalid source filename")

        if not valid_digest(source["sha256"]):
            raise ValueError("Invalid source SHA256")

        filenames.add(name)

    for report in reports:
        if type(report) is not dict:
            raise ValueError("Invalid campaign record")

        recorded = restore_hardware(
            report.get("hardware"),
            report.get("hardware_fingerprint"),
        )

        if recorded.fingerprint != hardware.fingerprint:
            raise ValueError("Campaign hardware mismatch")

    analyze_portable_campaigns(reports)

    return reports
