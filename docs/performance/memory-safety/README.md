# Persistent Memory Safety V1

**Cud4All / Ignition - Red Edition**

Cross-hardware validation of persistent memory safety
on AMD RDNA 2 and RDNA 3 architectures.

## Cross-Hardware Validation

![Cross-Hardware Validation](validation_matrix.png)

| Hardware | CPU-only | CPU + OpenCL |
|---|---:|---:|
| Radeon 680M (RDNA 2) | 997 | 1106 |
| Radeon RX 7600 (RDNA 3) | 997 | 1106 |

- Regression runs: 4
- Passed: 4206
- Skipped: 174
- Failed: 0

These totals aggregate four regression runs.
They do not represent 4206 unique test cases.

## Memory Safety Test Coverage

![Memory Safety Test Coverage](safety_coverage.png)

| Protection | Dedicated test cases |
|---|---:|
| Array metadata protection | 30 |
| Memory tracker membership | 8 |
| Session membership enforcement | 20 |
| Direct operator protection | 48 |
| **Total** | **106** |

## Persistent Memory Safety Architecture

![Persistent Memory Safety Architecture](memory_safety_architecture.png)

The supported public execution path enforces backend
compatibility, session membership and logical memory
budget checks.

Direct operators are restricted for session-managed arrays.
Array metadata is exposed through read-only properties.

## Scope and Limitations

Persistent Memory Safety V1 provides logical memory
accounting and public API safeguards.

It is not a physical VRAM security boundary, a process
isolation mechanism or a security sandbox.

The performance overhead of these protections remains
to be measured separately.

## Vector Reports

- [Cross-Hardware Validation](validation_matrix.svg)
- [Memory Safety Test Coverage](safety_coverage.svg)
- [Memory Safety Architecture](memory_safety_architecture.svg)

## Reproducibility

From the repository root, using the project environment
with Matplotlib, NumPy and Pillow installed:

~~~powershell
.\.venv\Scripts\python.exe tools/generate_memory_safety_report.py
~~~

The generator reproduces the six graphical reports
from the recorded validation figures.

It does not rerun the regression test suite.

## Traceability

| Milestone | Commit |
|---|---|
| Persistent Memory Safety V1 | `769b44c` |
| Cross-hardware validation documentation | `672a91f` |
| Red Edition graphical reports | `c9e752f` |

Validation date: 2026-12-05

---

**Cud4All - Ignition - Red Edition**
