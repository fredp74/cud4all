# Cud4All - Compatibility Matrix

## Ignition Alpha

Last updated: 2026-11-30

Cud4All currently provides a NumPy CPU backend and
an experimental native OpenCL GPU backend.

Compatibility applies only to implemented operations
and explicitly tested configurations.

## Hardware compatibility

| Hardware | Operating system | Target | Doctor | OpenCL compute | Benchmarks | CUDA interoperability |
|---|---|---|---|---|---|---|
| Radeon RX 7600 8 GiB | Windows 11 | gfx1102 | PASS | PASS | 3/3 PASS | Not tested |
| Radeon 680M | Windows 11 | gfx1035 | PASS | PASS | 3/3 PASS | Not tested |
| Radeon 680M | Debian WSL | gfx1035 host | Pending | Pending | Pending | Not tested |
| Other AMD GPUs | Windows / Linux | Various | Not tested | Not tested | Not tested | Not tested |
| Intel GPUs | Windows / Linux | Various | Not tested | Not tested | Not tested | Not tested |
| NVIDIA GPUs | Windows / Linux | Various | Not tested | Not tested | Not tested | Not tested |

## Validated physical devices

### AMD Radeon RX 7600

| Property | Value |
|---|---|
| Architecture | RDNA 3 |
| OpenCL identifier | gfx1102 |
| GPU type | Discrete |
| OpenCL global memory | 7.98 GiB |
| Windows GPU driver | 32.0.32029.2010 |
| OpenCL device version | 2.0 |
| Python | 3.12.10 |
| NumPy | 2.5.5 |
| PyOpenCL | 2026.1.5 |
| Automated tests | 48/48 PASS |
| Benchmark suites | 3/3 PASS |

### AMD Radeon 680M

| Property | Value |
|---|---|
| System | GMKtec M7 |
| CPU | AMD Ryzen 7 PRO 6850H |
| CPU cores / threads | 8 / 16 |
| Architecture | RDNA 2 |
| OpenCL identifier | gfx1035 |
| GPU type | Integrated |
| System memory | 32 GiB DDR5-4800 |
| OpenCL global memory | 14.42 GiB |
| Windows GPU driver | 32.0.21045.29003 |
| OpenCL driver | 3652.0 (PAL,LC) |
| OpenCL device version | 2.0 |
| Python | 3.13.14 |
| NumPy | 2.5.5 |
| PyOpenCL | 2026.1.5 |
| Automated tests | 48/48 PASS |
| Benchmark suites | 3/3 PASS |
| Tested commit | fafb216 |

## Functional compatibility

| Operation | CPU | RX 7600 | Radeon 680M |
|---|---|---|---|
| FP32 array creation | PASS | PASS | PASS |
| Array roundtrip | PASS | PASS | PASS |
| Elementwise addition | PASS | PASS | PASS |
| Elementwise multiplication | PASS | PASS | PASS |
| Chained operations | PASS | PASS | PASS |
| Square matrix multiplication | PASS | PASS | PASS |
| Rectangular matrix multiplication | PASS | PASS | PASS |
| Shape validation | PASS | PASS | PASS |
| Invalid operand handling | PASS | PASS | PASS |
| Device isolation | PASS | PASS | PASS |
| Synchronization | PASS | PASS | PASS |

## OpenCL device capabilities

| Capability | RX 7600 | Radeon 680M |
|---|---|---|
| OpenCL C | 2.0 | 2.0 |
| Reported compute units | 16 | 6 |
| Local memory | 32 KiB | 64 KiB |
| Maximum workgroup size | 256 | 256 |
| Preferred workgroup multiple | 32 | 32 |
| Unified host/device memory | No | Yes |
| FP16 extension | Reported | Reported |
| FP64 extension | Reported | Reported |
| SVM coarse-grain buffer | Reported | Reported |
| SVM fine-grain buffer | Reported | Reported |
| SVM fine-grain system | No | No |

Reported capabilities are not equivalent to validated
Cud4All features.

OpenCL compute unit counts may differ from marketed
physical compute unit counts.

## Additional runtime discovery

| Runtime | RX 7600 | Radeon 680M |
|---|---|---|
| Native AMD OpenCL | Validated | Validated |
| Microsoft OpenCLOn12 | Not recorded | Detected, unvalidated |
| Native AMD Vulkan | Detected | Detected |
| Mesa Dozen | Not recorded | Detected, unvalidated |
| HIP / ROCm tools | Not detected on PATH | Not detected on PATH |
| CUDA interoperability | Not tested | Not tested |

On the Radeon 680M system, clinfo encountered
clCreateKernel(-5) while inspecting OpenCLOn12.

Native AMD OpenCL computation was unaffected in the
completed tests.

Vulkan device discovery succeeded, but Vulkan compute
execution has not been validated.

## Python compatibility

| Python version | Physical hardware validation |
|---|---|
| 3.10 | Pending |
| 3.11 | Pending |
| 3.12 | PASS - Radeon RX 7600 |
| 3.13 | PASS - Radeon 680M |

GitHub Actions is configured separately for CPU tests
and diagnostics on Windows and Linux.

CI results must not be interpreted as physical GPU
validation.

## Memory architecture

Discrete GPUs generally use dedicated device memory.

Integrated GPUs use shared system memory. The amount
reported as OpenCL global memory is not dedicated VRAM
and does not guarantee that the entire amount can be
allocated simultaneously.

Unified memory does not guarantee zero-copy execution.

Shared memory and SVM optimizations remain research
objectives.

## Performance documentation

### Radeon RX 7600

- [First Compute](docs/benchmarks/rx7600-first-compute.md)
- [Persistent Compute](docs/benchmarks/rx7600-persistent-compute.md)
- [GEMM](docs/benchmarks/rx7600-gemm-compute.md)

### Radeon 680M

- [First Compute](docs/benchmarks/680m-first-compute.md)
- [Persistent Compute](docs/benchmarks/680m-persistent-compute.md)
- [GEMM](docs/benchmarks/680m-gemm-compute.md)

### Cross-architecture analysis

- [RDNA 2 vs RDNA 3](docs/benchmarks/rdna2-vs-rdna3.md)

## Status definitions

- PASS: successfully tested on the specified configuration.
- Validated: implemented functionality passed physical-device tests.
- Reported: capability advertised by the runtime.
- Detected: runtime or device discovered, compute not validated.
- Pending: validation planned but not completed.
- Not tested: no completed validation available.
- Not recorded: information unavailable in existing test records.

## Known limitations

- Early Alpha software.
- FP32 compute operations only.
- Limited mathematical operation coverage.
- No automatic backend selection.
- No validated Vulkan compute backend.
- No validated HIP / ROCm backend.
- No validated CUDA interoperability.
- No Linux or WSL physical GPU compute validation yet.
- Performance results are workload and system dependent.

---

Cud4All - Your GPU. Your Data. Your Freedom.
