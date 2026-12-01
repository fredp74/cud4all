"""Tests for portable historical campaign validation."""

import pytest

from cud4all.portable import _strict_json_loads


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{}', {}),
        ('[]', []),
        ('{"value": 42}', {"value": 42}),
        ('{"value": 1.25}', {"value": 1.25}),
        ('{"value": true}', {"value": True}),
        ('{"value": null}', {"value": None}),
        ('{"value": "gfx1102"}', {"value": "gfx1102"}),
        ('{"a": {"b": 2}}', {"a": {"b": 2}}),
    ],
)
def test_valid_json(text, expected):
    assert _strict_json_loads(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1, "a": 2}',
        '{"outer": {"a": 1, "a": 2}}',
        '[{"a": 1, "a": 2}]',
        '{"a": 1, "\\u0061": 2}',
    ],
)
def test_duplicate_json_keys(text):
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        _strict_json_loads(text)


@pytest.mark.parametrize(
    "text",
    [
        'NaN',
        'Infinity',
        '-Infinity',
        '{"value": NaN}',
        '{"value": Infinity}',
        '[NaN]',
    ],
)
def test_invalid_json_constants(text):
    with pytest.raises(ValueError, match="Invalid JSON constant"):
        _strict_json_loads(text)


@pytest.mark.parametrize(
    "text",
    [
        '1e999',
        '-1e999',
        '{"value": 1e999}',
        '[1e999]',
    ],
)
def test_non_finite_json_numbers(text):
    with pytest.raises(ValueError, match="Non-finite JSON number"):
        _strict_json_loads(text)


@pytest.mark.parametrize(
    "text",
    [
        '',
        '{',
        '{"value":}',
        '{"value": 1,}',
        '{}{}',
    ],
)
def test_malformed_json(text):
    with pytest.raises(ValueError):
        _strict_json_loads(text)



from copy import deepcopy
from dataclasses import replace

from cud4all.hardware import (
    HardwareInfo,
    SystemInfo,
    OpenCLDeviceInfo,
)

from cud4all.portable import restore_hardware


@pytest.fixture
def recorded_hardware():
    system = SystemInfo(
        operating_system="Synthetic OS",
        architecture="AMD64",
        processor="Synthetic CPU",
        logical_cpus=16,
        python="3.12.10",
        numpy="2.5.5",
        pyopencl="2026.1.5",
        cud4all="0.0.1",
    )

    gpu = OpenCLDeviceInfo(
        platform_name="AMD OpenCL",
        platform_vendor="Advanced Micro Devices, Inc.",
        platform_version="OpenCL 2.1",
        name="synthetic-gpu",
        vendor="Advanced Micro Devices, Inc.",
        vendor_id=0x1002,
        driver_version="1.0",
        opencl_version="OpenCL 2.0",
        compute_units=16,
        clock_mhz=2000,
        global_memory=8 * 1024**3,
        max_allocation=4 * 1024**3,
        local_memory=32768,
        unified_memory=False,
        address_bits=64,
        max_workgroup=256,
    )

    return HardwareInfo(
        system=system,
        devices=(gpu,),
        opencl_status="available",
    )


def test_restore_hardware(recorded_hardware):
    restored = restore_hardware(
        recorded_hardware.to_dict(),
        recorded_hardware.fingerprint,
    )

    assert restored == recorded_hardware


def test_restore_exact_inventory(recorded_hardware):
    inventory = recorded_hardware.to_dict()

    restored = restore_hardware(
        inventory,
        recorded_hardware.fingerprint,
    )

    assert restored.to_dict() == inventory


def test_restore_without_inspection(
    recorded_hardware, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Local hardware inspection forbidden")

    monkeypatch.setattr(
        "cud4all.hardware.inspect_hardware",
        forbidden,
    )

    restored = restore_hardware(
        recorded_hardware.to_dict(),
        recorded_hardware.fingerprint,
    )

    assert restored == recorded_hardware


def test_restore_device_order(recorded_hardware):
    second = replace(
        recorded_hardware.devices[0],
        name="second-gpu",
    )

    hardware = replace(
        recorded_hardware,
        devices=recorded_hardware.devices + (second,),
    )

    inventory = hardware.to_dict()
    inventory["devices"].reverse()

    restored = restore_hardware(
        inventory, hardware.fingerprint
    )

    assert restored.fingerprint == hardware.fingerprint


@pytest.mark.parametrize(
    "fingerprint",
    [
        None,
        "",
        "0" * 64,
        "invalid",
        123,
    ],
)
def test_invalid_hardware_fingerprint(
    recorded_hardware, fingerprint
):
    with pytest.raises(
        ValueError, match="Hardware fingerprint mismatch"
    ):
        restore_hardware(
            recorded_hardware.to_dict(),
            fingerprint,
        )


@pytest.mark.parametrize(
    "inventory",
    [None, [], "", 123, {}],
)
def test_invalid_inventory(recorded_hardware, inventory):
    with pytest.raises(ValueError):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


@pytest.mark.parametrize(
    "version",
    [0, 2, True, "1", None],
)
def test_invalid_hardware_schema(
    recorded_hardware, version
):
    inventory = recorded_hardware.to_dict()
    inventory["schema_version"] = version

    with pytest.raises(
        ValueError, match="Unsupported hardware schema"
    ):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


@pytest.mark.parametrize(
    "status",
    [
        "partial",
        "disabled",
        "no_gpu",
        "not_available",
        "enumeration_failed",
    ],
)
def test_incomplete_inventory(recorded_hardware, status):
    inventory = recorded_hardware.to_dict()
    inventory["opencl_status"] = status

    with pytest.raises(
        ValueError, match="Complete OpenCL inventory required"
    ):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


@pytest.mark.parametrize(
    "devices",
    [[], None, {}, "gpu"],
)
def test_invalid_device_collection(
    recorded_hardware, devices
):
    inventory = recorded_hardware.to_dict()
    inventory["devices"] = devices

    with pytest.raises(
        ValueError, match="Recorded GPU inventory required"
    ):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("logical_cpus", True),
        ("logical_cpus", "16"),
        ("logical_cpus", -1),
        ("python", None),
        ("architecture", 123),
        ("numpy", False),
    ],
)
def test_invalid_system_fields(
    recorded_hardware, field, value
):
    inventory = recorded_hardware.to_dict()
    inventory["system"][field] = value

    with pytest.raises(ValueError):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("vendor_id", True),
        ("vendor_id", "4098"),
        ("compute_units", -1),
        ("global_memory", -1),
        ("local_memory", 32.5),
        ("unified_memory", 1),
        ("name", None),
        ("driver_version", 123),
    ],
)
def test_invalid_gpu_fields(
    recorded_hardware, field, value
):
    inventory = recorded_hardware.to_dict()
    inventory["devices"][0][field] = value

    with pytest.raises(ValueError):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


@pytest.mark.parametrize(
    "section",
    ["inventory", "system", "device"],
)
@pytest.mark.parametrize(
    "mutation",
    ["missing", "extra"],
)
def test_invalid_record_fields(
    recorded_hardware, section, mutation
):
    inventory = recorded_hardware.to_dict()

    records = {
        "inventory": inventory,
        "system": inventory["system"],
        "device": inventory["devices"][0],
    }

    record = records[section]

    if mutation == "missing":
        record.pop(next(iter(record)))
    else:
        record["unexpected_field"] = 123

    with pytest.raises(ValueError):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


def test_modified_inventory(recorded_hardware):
    inventory = deepcopy(recorded_hardware.to_dict())
    inventory["devices"][0]["driver_version"] = "modified"

    with pytest.raises(
        ValueError, match="Hardware fingerprint mismatch"
    ):
        restore_hardware(
            inventory,
            recorded_hardware.fingerprint,
        )


def test_optional_runtime_versions(recorded_hardware):
    system = replace(
        recorded_hardware.system,
        numpy=None,
        pyopencl=None,
        cud4all=None,
    )

    hardware = replace(
        recorded_hardware,
        system=system,
    )

    assert restore_hardware(
        hardware.to_dict(),
        hardware.fingerprint,
    ) == hardware



from dataclasses import asdict

from cud4all.calibration import VECTOR_SIZES, MATRIX_SIZES
from cud4all.stability import analyze_samples
from cud4all.portable import analyze_portable_campaigns


def synthetic_timing(total, repeats=5):
    samples = {
        "upload_ms": [total * 0.25] * repeats,
        "compute_ms": [total * 0.50] * repeats,
        "download_ms": [total * 0.25] * repeats,
        "total_ms": [total] * repeats,
    }

    return {
        **{key: values[0] for key, values in samples.items()},
        "samples_ms": samples,
        "stability": asdict(
            analyze_samples(samples["total_ms"])
        ),
        "max_abs_error": 0.0,
        "status": "PASS",
    }


@pytest.fixture
def portable_reports(recorded_hardware):
    reports = []

    for day in range(1, 4):
        report = {
            "benchmark": "Cud4All API Performance",
            "calibration_schema_version": 2,
            "calibration_protocol": "api-fp32-v2",
            "created_at": f"2026-12-0{day}T12:00:00+00:00",
            "hardware_fingerprint": recorded_hardware.fingerprint,
            "hardware": recorded_hardware.to_dict(),
            "selected_gpu": recorded_hardware.devices[0].name,
            "selected_gpu_identity": asdict(
                recorded_hardware.devices[0]
            ),
            "platform": recorded_hardware.system.operating_system,
            "processor": recorded_hardware.system.processor,
            "python": recorded_hardware.system.python,
            "numpy": recorded_hardware.system.numpy,
            "cud4all": recorded_hardware.system.cud4all,
            "dtype": "float32",
            "seed": 42,
            "repeats": 5,
            "devices": {
                "cpu": "Synthetic CPU",
                "opencl": "Synthetic GPU",
            },
            "results": [],
        }

        for operation in ("add", "multiply", "chain", "matmul"):
            sizes = (
                MATRIX_SIZES
                if operation == "matmul"
                else VECTOR_SIZES
            )

            for size in sizes:
                cpu = float(20 + day)
                gpu = float(10 + day)

                report["results"].append({
                    "operation": operation,
                    "size": size,
                    "shape": (
                        [size, size]
                        if operation == "matmul"
                        else [size]
                    ),
                    "cpu": synthetic_timing(cpu),
                    "opencl": synthetic_timing(gpu),
                    "speedup": cpu / gpu,
                    "winner": "GPU",
                })

        reports.append(report)

    return reports


def test_portable_analysis(portable_reports):
    metrics = analyze_portable_campaigns(portable_reports)

    assert len(metrics) == 48
    assert all(m.campaign_count == 3 for m in metrics)


def test_portable_medians(portable_reports):
    metrics = analyze_portable_campaigns(portable_reports)

    for metric in metrics:
        expected = (
            (21.0, 22.0, 23.0)
            if metric.backend == "cpu"
            else (11.0, 12.0, 13.0)
        )

        assert metric.campaign_medians == expected
        assert metric.dispersion.median == expected[1]


def test_portable_chronological_order(portable_reports):
    assert analyze_portable_campaigns(
        portable_reports
    ) == analyze_portable_campaigns(
        reversed(portable_reports)
    )


def test_portable_analysis_no_inspection(
    portable_reports, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Local hardware inspection forbidden")

    monkeypatch.setattr(
        "cud4all.hardware.inspect_hardware", forbidden
    )

    monkeypatch.setattr(
        "cud4all.campaigns.inspect_hardware", forbidden
    )

    assert len(
        analyze_portable_campaigns(portable_reports)
    ) == 48


def test_portable_local_equivalence(
    portable_reports, recorded_hardware, monkeypatch
):
    from cud4all.campaigns import analyze_campaigns

    monkeypatch.setattr(
        "cud4all.campaigns.inspect_hardware",
        lambda: recorded_hardware,
    )

    assert analyze_campaigns(
        portable_reports
    ) == analyze_portable_campaigns(
        portable_reports
    )


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_portable_campaigns(
    portable_reports, count
):
    with pytest.raises(ValueError):
        analyze_portable_campaigns(
            portable_reports[:count]
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("hardware_fingerprint", "0" * 64),
        ("hardware", None),
        ("selected_gpu", "wrong-gpu"),
        ("selected_gpu_identity", {}),
        ("calibration_schema_version", 1),
        ("calibration_protocol", "api-fp32-v1"),
        ("seed", 999),
        ("repeats", 6),
        ("dtype", "float64"),
        ("created_at", "invalid-date"),
        ("created_at", "2026-12-01T12:00:00+00:00"),
        ("results", []),
    ],
)
def test_invalid_portable_campaign(
    portable_reports, field, value
):
    portable_reports[1][field] = value

    with pytest.raises(ValueError):
        analyze_portable_campaigns(portable_reports)


def test_mixed_hardware_campaigns(
    portable_reports, recorded_hardware
):
    other = replace(
        recorded_hardware,
        system=replace(
            recorded_hardware.system,
            processor="Different CPU",
        ),
    )

    portable_reports[1]["hardware"] = other.to_dict()
    portable_reports[1]["hardware_fingerprint"] = (
        other.fingerprint
    )

    with pytest.raises(ValueError):
        analyze_portable_campaigns(portable_reports)


def test_portable_analysis_preserves_input(portable_reports):
    original = deepcopy(portable_reports)

    analyze_portable_campaigns(portable_reports)

    assert portable_reports == original


def test_invalid_portable_record(portable_reports):
    portable_reports[1] = None

    with pytest.raises(ValueError):
        analyze_portable_campaigns(portable_reports)


def test_portable_missing_workload(portable_reports):
    portable_reports[1]["results"].pop()

    with pytest.raises(ValueError):
        analyze_portable_campaigns(portable_reports)


def test_portable_corrupted_sample(portable_reports):
    portable_reports[1]["results"][0]["cpu"][
        "samples_ms"
    ]["total_ms"][0] = 999.0

    with pytest.raises(ValueError):
        analyze_portable_campaigns(portable_reports)



import hashlib
import json

from cud4all.portable import (
    _payload_digest,
    export_portable_campaigns,
    load_portable_campaigns,
)


@pytest.fixture
def campaign_files(tmp_path, portable_reports):
    paths = []

    for index, report in enumerate(portable_reports, 1):
        path = tmp_path / f"campaign-{index}.json"

        path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        paths.append(path)

    return paths


@pytest.fixture
def portable_bundle(tmp_path, campaign_files):
    return export_portable_campaigns(
        campaign_files,
        tmp_path / "portable.json",
    )


def read_bundle(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def rewrite_bundle(path, document):
    document.pop("payload_sha256", None)
    document["payload_sha256"] = _payload_digest(document)

    path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )


def test_export_created(portable_bundle):
    assert portable_bundle.is_file()
    assert portable_bundle.stat().st_size > 0


def test_export_schema(portable_bundle):
    document = read_bundle(portable_bundle)

    assert document["schema_version"] == 1
    assert document["format"] == "cud4all-portable-campaigns"
    assert len(document["campaigns"]) == 3


def test_export_source_hashes(portable_bundle, campaign_files):
    document = read_bundle(portable_bundle)

    for path, source in zip(
        campaign_files, document["source_sha256"]
    ):
        assert source["filename"] == path.name
        assert source["sha256"] == hashlib.sha256(
            path.read_bytes()
        ).hexdigest()


def test_export_payload_digest(portable_bundle):
    document = read_bundle(portable_bundle)
    digest = document.pop("payload_sha256")

    assert digest == _payload_digest(document)


def test_portable_roundtrip(portable_bundle, portable_reports):
    assert load_portable_campaigns(
        portable_bundle
    ) == portable_reports


def test_roundtrip_statistics(
    portable_bundle, portable_reports
):
    imported = load_portable_campaigns(portable_bundle)

    assert analyze_portable_campaigns(
        imported
    ) == analyze_portable_campaigns(
        portable_reports
    )


def test_import_without_original_files(
    portable_bundle, campaign_files, portable_reports
):
    for path in campaign_files:
        path.unlink()

    assert load_portable_campaigns(
        portable_bundle
    ) == portable_reports


def test_offline_roundtrip(
    campaign_files, portable_reports, tmp_path, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Local hardware inspection forbidden")

    monkeypatch.setattr(
        "cud4all.hardware.inspect_hardware", forbidden
    )

    monkeypatch.setattr(
        "cud4all.campaigns.inspect_hardware", forbidden
    )

    output = export_portable_campaigns(
        campaign_files,
        tmp_path / "offline.json",
    )

    assert load_portable_campaigns(output) == portable_reports


def test_export_no_overwrite(portable_bundle, campaign_files):
    original = portable_bundle.read_bytes()

    with pytest.raises(FileExistsError):
        export_portable_campaigns(
            campaign_files, portable_bundle
        )

    assert portable_bundle.read_bytes() == original


def test_export_deterministic(campaign_files, tmp_path):
    first = export_portable_campaigns(
        campaign_files, tmp_path / "first.json"
    )

    second = export_portable_campaigns(
        reversed(campaign_files), tmp_path / "second.json"
    )

    assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize("count", [0, 1])
def test_export_insufficient_sources(
    campaign_files, tmp_path, count
):
    output = tmp_path / "invalid.json"

    with pytest.raises(ValueError):
        export_portable_campaigns(
            campaign_files[:count], output
        )

    assert not output.exists()


def test_export_duplicate_sources(campaign_files, tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        export_portable_campaigns(
            [campaign_files[0], campaign_files[0]],
            tmp_path / "invalid.json",
        )


@pytest.mark.parametrize(
    "content",
    [
        '{"a": 1, "a": 2}',
        '{"value": NaN}',
        '{"value": 1e999}',
        '{',
    ],
)
def test_export_invalid_json(
    campaign_files, tmp_path, content
):
    campaign_files[0].write_text(
        content, encoding="utf-8"
    )

    output = tmp_path / "invalid.json"

    with pytest.raises(ValueError):
        export_portable_campaigns(
            campaign_files, output
        )

    assert not output.exists()


def test_import_corrupted_payload(portable_bundle):
    document = read_bundle(portable_bundle)
    document["campaigns"][0]["seed"] = 999

    portable_bundle.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Payload SHA256 mismatch"):
        load_portable_campaigns(portable_bundle)


@pytest.mark.parametrize(
    "field, value",
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("format", "unknown"),
        ("hardware_fingerprint", "0" * 64),
        ("hardware", {}),
        ("campaigns", []),
        ("campaigns", None),
        ("source_sha256", []),
        ("source_sha256", None),
    ],
)
def test_import_invalid_metadata(
    portable_bundle, field, value
):
    document = read_bundle(portable_bundle)
    document[field] = value

    rewrite_bundle(portable_bundle, document)

    with pytest.raises(ValueError):
        load_portable_campaigns(portable_bundle)


@pytest.mark.parametrize(
    "filename",
    [
        "",
        ".",
        "..",
        "../campaign.json",
        "folder/campaign.json",
        "folder\\campaign.json",
        "C:campaign.json",
        None,
    ],
)
def test_import_invalid_source_filename(
    portable_bundle, filename
):
    document = read_bundle(portable_bundle)
    document["source_sha256"][0]["filename"] = filename

    rewrite_bundle(portable_bundle, document)

    with pytest.raises(ValueError, match="Invalid source filename"):
        load_portable_campaigns(portable_bundle)


@pytest.mark.parametrize(
    "digest",
    [None, "", "invalid", "G" * 64, 123],
)
def test_import_invalid_source_digest(
    portable_bundle, digest
):
    document = read_bundle(portable_bundle)
    document["source_sha256"][0]["sha256"] = digest

    rewrite_bundle(portable_bundle, document)

    with pytest.raises(ValueError, match="Invalid source SHA256"):
        load_portable_campaigns(portable_bundle)


def test_import_duplicate_source_filename(portable_bundle):
    document = read_bundle(portable_bundle)

    document["source_sha256"][1]["filename"] = (
        document["source_sha256"][0]["filename"]
    )

    rewrite_bundle(portable_bundle, document)

    with pytest.raises(ValueError, match="Invalid source filename"):
        load_portable_campaigns(portable_bundle)


def test_import_duplicate_json_key(portable_bundle):
    content = portable_bundle.read_text(encoding="utf-8")

    portable_bundle.write_text(
        '{"schema_version": 1,' + content.lstrip()[1:],
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_portable_campaigns(portable_bundle)


def test_import_invalid_campaign_with_valid_digest(
    portable_bundle
):
    document = read_bundle(portable_bundle)

    document["campaigns"][1]["results"][0]["cpu"][
        "samples_ms"
    ]["total_ms"][0] = 999.0

    rewrite_bundle(portable_bundle, document)

    with pytest.raises(ValueError):
        load_portable_campaigns(portable_bundle)



from cud4all.portable import _atomic_write


def test_atomic_write_success(tmp_path):
    output = tmp_path / "portable.json"

    _atomic_write(output, '{"valid": true}\n')

    assert output.read_bytes() == b'{"valid": true}\n'
    assert list(tmp_path.iterdir()) == [output]


def test_atomic_write_existing_file(tmp_path):
    output = tmp_path / "portable.json"
    output.write_bytes(b"original")

    with pytest.raises(FileExistsError):
        _atomic_write(output, "replacement")

    assert output.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [output]


def test_atomic_write_sync_failure(tmp_path, monkeypatch):
    output = tmp_path / "portable.json"

    def fail_sync(*args):
        raise OSError("Simulated disk failure")

    monkeypatch.setattr("os.fsync", fail_sync)

    with pytest.raises(OSError, match="Simulated disk failure"):
        _atomic_write(output, "content")

    assert not output.exists()
    assert not list(tmp_path.iterdir())


def test_atomic_write_publication_failure(tmp_path, monkeypatch):
    output = tmp_path / "portable.json"

    def fail_link(*args):
        raise OSError("Simulated publication failure")

    monkeypatch.setattr("os.link", fail_link)

    with pytest.raises(OSError, match="Simulated publication failure"):
        _atomic_write(output, "content")

    assert not output.exists()
    assert not list(tmp_path.iterdir())


def test_atomic_write_concurrent_creation(tmp_path, monkeypatch):
    import os

    output = tmp_path / "portable.json"
    original_link = os.link

    def concurrent_link(source, destination):
        output.write_bytes(b"concurrent content")
        original_link(source, destination)

    monkeypatch.setattr("os.link", concurrent_link)

    with pytest.raises(FileExistsError):
        _atomic_write(output, "replacement")

    assert output.read_bytes() == b"concurrent content"
    assert list(tmp_path.iterdir()) == [output]
