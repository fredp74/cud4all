# Persistent Memory Budget V1

## Overview

Persistent compute sessions support an optional logical memory
budget expressed in bytes.

The default configuration remains unlimited.

## Usage

~~~python
from cud4all.persistent import PersistentSession
from cud4all.budget import MemoryBudgetExceeded

with PersistentSession(
    "opencl",
    memory_limit_bytes=1024 * 1024
) as session:
    a = session.upload([1, 2, 3])
    b = session.upload([4, 5, 6])

    result = session.execute("add", a, b)

    print(session.download(result))
    print(session.memory_stats)
    print(session.memory_available_bytes)
~~~

## Features

- Optional per-session logical memory limit.
- Unlimited sessions by default.
- Pre-allocation checks for uploads.
- Pre-allocation checks for addition and multiplication.
- Output-size checks for rectangular matrix multiplication.
- Dedicated MemoryBudgetExceeded exception.
- Automatic logical budget recovery after array collection.
- Unchanged accounting after rejected allocations.
- CPU and OpenCL backend support.

## Exception diagnostics

MemoryBudgetExceeded inherits from MemoryError and exposes:

- limit_bytes
- live_bytes
- requested_bytes
- available_bytes

## Accounting semantics

The budget measures tracked FP32 array payloads.

Each element accounts for four bytes.

Input arrays and newly allocated results contribute to the
live logical memory total.

Downloads do not increase the tracked backend memory total.

Budget recovery follows the lifetime of tracked Array objects.

## Experimental validation

Date: 2026-12-03

Hardware:

- GMKtec M7
- AMD Ryzen 7 PRO 6850H
- AMD Radeon 680M
- Windows 11
- Python 3.13.14

| Test suite | Passed | Skipped | Duration |
| --- | ---: | ---: | ---: |
| Memory budget CPU and OpenCL | 75 | 0 | 1.90 s |
| CPU regression | 940 | 38 | 43.81 s |
| CPU and OpenCL regression | 1000 | 0 | 45.49 s |

All executed tests passed.

## Limitations

- Logical accounting is not physical VRAM accounting.
- Host-side conversion may allocate memory before budget checks.
- Internal backend allocations are not included.
- Pending GPU commands may retain buffers beyond Array lifetime.
- Direct Array operations bypass session budget enforcement.
- Public Array metadata must not be modified by callers.
- Concurrent allocations are not protected by atomic reservations.
- Available logical budget does not guarantee allocation success.
- Validation is limited to the two tested hardware configurations.

## Millennium milestone

On December 3, 2026, Cud4All reached 1000 passing tests
in a single CPU and OpenCL regression run.

Zero failures.

CUD4ALL - IGNITION

## Cross-hardware validation

Date: 2026-12-03

Validated revision: `815279a`

| Configuration | Radeon 680M | Radeon RX 7600 |
| --- | --- | --- |
| Architecture | RDNA 2 | RDNA 3 |
| Python | 3.13.14 | 3.12.10 |
| CPU tests passed | 940 | 940 |
| CPU tests skipped | 38 | 38 |
| CPU duration | 43.81 s | 30.16 s |
| CPU and OpenCL tests passed | 1000 | 1000 |
| CPU and OpenCL duration | 45.49 s | 29.88 s |
| Failures | 0 | 0 |

Across the four regression runs:

- 3880 successful test executions.
- 76 skipped test executions.
- Zero failures.

These totals represent cumulative test executions,
not distinct test cases.

Both hardware configurations passed the complete
CPU and OpenCL regression suite.

The results establish regression-suite consistency
on the tested configurations, not universal compatibility.

Suite durations are not isolated GPU performance benchmarks.
