# Cud4All - RDNA 2 vs RDNA 3

## Ignition Alpha hardware validation

Date: 2026-11-30

## Objective

Evaluate the portability, numerical correctness and
performance of Cud4All across discrete and integrated
AMD GPU architectures.

## Hardware and software

| Component | Radeon RX 7600 | Radeon 680M |
|---|---|---|
| Architecture | RDNA 3 | RDNA 2 |
| OpenCL identifier | gfx1102 | gfx1035 |
| GPU type | Discrete | Integrated |
| CPU | Not recorded | Ryzen 7 PRO 6850H |
| System RAM | Not recorded | 32 GiB DDR5-4800 |
| GPU memory architecture | Dedicated | Shared |
| OpenCL global memory | 7.98 GiB | 14.42 GiB |
| OpenCL local memory | 32 KiB | 64 KiB |
| Reported compute units | 16 | 6 |
| Maximum workgroup size | 256 | 256 |
| Preferred workgroup multiple | 32 | 32 |
| Unified host/device memory | No | Yes |
| OpenCL device version | 2.0 | 2.0 |
| Operating system | Windows 11 | Windows 11 |
| Python | 3.12.10 | 3.13.14 |
| NumPy | 2.5.5 | 2.5.5 |
| PyOpenCL | 2026.1.5 | 2026.1.5 |

OpenCL-reported compute units do not necessarily represent
the marketed physical compute unit count.

Reported global memory on an integrated GPU is not
dedicated physical VRAM.

## Functional validation

| Test category | RX 7600 | Radeon 680M |
|---|---:|---:|
| CPU compute tests | 22/22 | 22/22 |
| OpenCL compute tests | 22/22 | 22/22 |
| Diagnostic tests | 3/3 | 3/3 |
| Unknown backend validation | 1/1 | 1/1 |
| Total | 48/48 | 48/48 |

Combined test executions: 96/96 passed.

The same compute engine implementation was used on both
GPU architectures.

## First Compute

| Metric | RX 7600 | Radeon 680M |
|---|---:|---:|
| GPU kernel | 0.465 ms | 1.902 ms |
| GPU total | 13.435 ms | 15.382 ms |
| Effective bandwidth | 258.01 GB/s | 63.10 GB/s |
| Kernel speedup | 15.54x | 4.93x |
| End-to-end speedup | 0.54x | 0.61x |
| Validation | PASS | PASS |

## Persistent Compute

| Metric | RX 7600 | Radeon 680M |
|---|---:|---:|
| GPU kernels | 49.176 ms | 189.669 ms |
| GPU total | 63.359 ms | 205.346 ms |
| Kernel speedup | 5.36x | 1.80x |
| End-to-end speedup | 4.16x | 1.66x |
| Validation | PASS | PASS |

## GEMM

Tiled kernel throughput in GFLOP/s:

| Matrix size | RX 7600 | Radeon 680M |
|---|---:|---:|
| 512 | 1409.26 | 149.09 |
| 1024 | 1415.57 | 351.14 |
| 2048 | 1391.61 | 402.10 |

End-to-end speedup versus each system's CPU:

| Matrix size | RX 7600 | Radeon 680M |
|---|---:|---:|
| 512 | 0.70x | 0.19x |
| 1024 | 1.47x | 0.42x |
| 2048 | 1.22x | 0.52x |

All matrix configurations passed numerical validation
on both systems.

## Workload-dependent backend preference

Based on the measured end-to-end execution times:

| Workload | RX 7600 system | Radeon 680M system |
|---|---|---|
| Single vector addition | CPU | CPU |
| Persistent accumulation | GPU | GPU |
| GEMM 512 | CPU | CPU |
| GEMM 1024 | GPU | CPU |
| GEMM 2048 | GPU | CPU |

These preferences are specific to the tested configurations
and workloads, not universal hardware recommendations.

## Architectural implications

The results support further development of:

### Adaptive compute selection

Backend selection based on workload size, hardware
capabilities, memory residency and execution overhead.

### Adaptive memory management

Research into persistent buffers, shared allocations,
memory mapping and OpenCL Shared Virtual Memory.

### Kernel autotuning

Research into hardware-dependent tile sizes, workgroup
configuration and memory access strategies.

These features are research objectives and are not yet
implemented in Ignition Alpha.

## Additional runtime discovery

The Radeon 680M system exposes:

- Native AMD OpenCL 2.0
- Microsoft OpenCLOn12 3.0
- Native AMD Vulkan 1.4.315
- Mesa Dozen Vulkan 1.2.359

The native AMD OpenCL runtime was used for all benchmarks.

OpenCLOn12 enumeration encountered clCreateKernel(-5).
Its compute compatibility remains unvalidated.

Vulkan discovery succeeded with loader/layer warnings.
Vulkan compute execution has not been tested.

## Limitations

- Two physical systems.
- Different CPU platforms.
- Different Python versions.
- No controlled thermal or power measurements.
- Standalone OpenCL performance benchmarks.
- No full Cud4All API performance benchmark yet.
- No Linux or WSL compute validation yet.
- No CUDA or ROCm compatibility validation.

## Detailed reports

### Radeon RX 7600

- [First Compute](rx7600-first-compute.md)
- [Persistent Compute](rx7600-persistent-compute.md)
- [GEMM](rx7600-gemm-compute.md)

### Radeon 680M

- [First Compute](680m-first-compute.md)
- [Persistent Compute](680m-persistent-compute.md)
- [GEMM](680m-gemm-compute.md)

## Conclusion

Cud4All Ignition Alpha successfully demonstrates functional
portability across AMD RDNA 2 and RDNA 3 GPU architectures.

Persistent GPU computation provides measurable acceleration
on both tested systems.

The results also demonstrate that GPU execution is not
always faster than optimized CPU computation.

Future Cud4All development should prioritize intelligent
resource utilization rather than unconditional GPU offloading.

---

Cud4All - Your GPU. Your Data. Your Freedom.
