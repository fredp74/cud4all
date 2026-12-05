# Persistent Memory Safety V1

CUD4ALL - IGNITION

Date: 2026-12-05

## Overview

Persistent Memory Safety V1 strengthens logical memory
accounting and budget enforcement through public API
protections.

## Array metadata protection

The following public Array properties are read-only:

- shape
- dtype
- ndim
- size
- nbytes

Assignment and deletion raise AttributeError.

Existing metadata reads remain supported.

## Memory tracker membership

MemoryTracker.contains(array) checks whether an exact
Array instance is registered in the tracker.

Membership checks use object identity and weak references.

Expected average lookup complexity is O(1).

Membership checks do not modify memory counters or retain
additional strong references to arrays.

## Session membership enforcement

Persistent sessions validate both backend identity
and tracker membership.

Unregistered arrays are rejected even when they share
the same backend instance.

Foreign session arrays remain unsupported.

## Direct operator protection

Session-managed arrays cannot use direct arithmetic
operators:

- Addition (+)
- Multiplication (*)
- Matrix multiplication (@)

These operations raise RuntimeError and require
session.execute() instead.

The restriction applies to both operands, including
mixed classic and persistent arrays.

It also applies to unlimited and closed sessions.

Classic device arrays retain their existing operators.

## Supported usage

~~~python
from cud4all.persistent import PersistentSession

with PersistentSession(
    "opencl",
    memory_limit_bytes=48,
) as session:
    a = session.upload([[1, 2], [3, 4]])
    b = session.upload([[1, 1], [1, 1]])

    result = session.execute("add", a, b)
    actual = session.download(result)

    print(session.memory_stats)
~~~

Direct result.numpy() remains supported, including
after session closure.

## Compatibility

This release intentionally restricts direct arithmetic
on persistent arrays.

Applications must use session.execute() for persistent
computations.

Classic Array arithmetic remains unchanged.

## Experimental validation

Hardware: AMD Radeon 680M (RDNA 2)

System: GMKtec M7, Ryzen 7 PRO 6850H

Python: 3.13.14

| Dedicated test suite | Passed |
| --- | ---: |
| Array metadata protection | 30 |
| Memory tracker membership | 8 |
| Session membership enforcement | 20 |
| Direct operator protection | 48 |
| Total | 106 |

| Regression suite | Passed | Skipped | Duration |
| --- | ---: | ---: | ---: |
| CPU | 997 | 87 | 46.68 s |
| CPU and OpenCL | 1106 | 0 | 47.47 s |

All executed tests passed.

## Cross-hardware validation

Validated implementation commit: 769b44c

Date: 2026-12-05

| System | GPU architecture | Mode | Passed | Skipped | Duration |
| --- | --- | --- | ---: | ---: | ---: |
| GMKtec M7 | RDNA 2 | CPU | 997 | 87 | 46.68 s |
| GMKtec M7 | RDNA 2 | CPU + OpenCL | 1106 | 0 | 47.47 s |
| Ryzen 7 5700X | RDNA 3 | CPU | 997 | 87 | 31.00 s |
| Ryzen 7 5700X | RDNA 3 | CPU + OpenCL | 1106 | 0 | 30.58 s |

RX 7600 system: Python 3.12.10.

Cumulative validation results:

- 4206 successful test executions.
- 174 skipped test executions.
- Zero failures.
- Four successful regression runs.
- Two AMD GPU architectures.

These totals include repeated execution of the same
test suite across systems and configurations.

Suite durations are not isolated benchmarks of
memory protection overhead.

## Limitations

- Protection applies to supported public API operations.
- Private attributes and methods remain accessible.
- This is not a security sandbox.
- Logical accounting does not measure physical VRAM usage.
- Concurrent allocations are not atomically reserved.
- Protection overhead has not yet been benchmarked.


CUD4ALL - IGNITION
