# Cud4All - Radeon 680M First Compute

## Validation date

2026-11-30

## Environment

| Component | Configuration |
|---|---|
| System | GMKtec M7 |
| CPU | AMD Ryzen 7 PRO 6850H |
| CPU cores / threads | 8 / 16 |
| GPU | AMD Radeon 680M |
| Architecture | RDNA 2 |
| OpenCL device | gfx1035 |
| RAM | 32 GiB (2 x 16 GiB) |
| Memory speed | DDR5-4800 |
| Operating system | Windows 11 |
| Windows GPU driver | 32.0.21045.29003 |
| OpenCL driver | 3652.0 (PAL,LC) |
| OpenCL platform | AMD Accelerated Parallel Processing |
| OpenCL device version | 2.0 |
| OpenCL C | 2.0 |
| Python | 3.13.14 |
| NumPy | 2.5.5 |
| PyOpenCL | 2026.1.5 |
| Git commit | fafb216 |

## Workload

Native OpenCL vector addition:

    C = A + B

- Elements: 10,000,000
- Precision: FP32
- Logical data volume: 120 MB
- Random seed: 42
- Measurement: median of 10 iterations
- GPU profiling enabled
- GPU warm-up performed before measurement

## Results

| Metric | Radeon 680M |
|---|---:|
| CPU NumPy | 9.381 ms |
| GPU kernel | 1.902 ms |
| GPU with transfers | 15.382 ms |
| Kernel speedup | 4.93x |
| End-to-end speedup | 0.61x |
| Effective kernel bandwidth | 63.10 GB/s |
| Maximum absolute error | 0.0 |
| Validation | PASS |

## Comparison with Radeon RX 7600

| Metric | RX 7600 | Radeon 680M |
|---|---:|---:|
| CPU NumPy | 7.228 ms | 9.381 ms |
| GPU kernel | 0.465 ms | 1.902 ms |
| GPU with transfers | 13.435 ms | 15.382 ms |
| Kernel speedup | 15.54x | 4.93x |
| End-to-end speedup | 0.54x | 0.61x |
| Effective bandwidth | 258.01 GB/s | 63.10 GB/s |
| Maximum error | 0.0 | 0.0 |
| Validation | PASS | PASS |

## Memory architecture

The Radeon 680M is an integrated GPU using shared system memory.

The native AMD OpenCL runtime reports:

- Global memory: 15,482,454,016 bytes
- Maximum allocation: 9,509,363,712 bytes
- Local memory: 65,536 bytes
- Unified host/device memory: Yes
- Maximum workgroup size: 256
- Preferred workgroup multiple: 32

The reported 14.42 GiB of global memory must not be interpreted
as dedicated physical VRAM.

## Observations

The GPU kernel is approximately 4.93 times faster than
the NumPy CPU operation.

However, explicit memory transfers and execution overhead
make the complete GPU operation slower than the CPU.

The Radeon 680M achieves approximately 24.5 percent of the
effective kernel bandwidth measured on the Radeon RX 7600.

These results motivate further research into persistent
buffers, shared memory and adaptive backend selection.

## Limitations

- Single system and driver configuration.
- Different CPU platforms in the hardware comparison.
- Standalone OpenCL benchmark, not full Cud4All API performance.
- GPU compilation and buffer allocation excluded from timing.
- Effective bandwidth is calculated from logical data volume.
- Unified memory does not guarantee zero-copy execution.
- CUDA compatibility remains untested.

## Reproduction

From the repository root:

    python -m pip install -e ".[opencl,test]"
    python benchmarks/first_compute.py

## Related documentation

- [Benchmark source](../../benchmarks/first_compute.py)
- [Radeon RX 7600 report](rx7600-first-compute.md)

## Conclusion

PASS.

Cud4All successfully reproduces its Genesis First Compute
milestone on an AMD RDNA 2 integrated GPU without changes
to the benchmark implementation.

---

Cud4All - Your GPU. Your Data. Your Freedom.
