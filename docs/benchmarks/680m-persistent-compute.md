# Cud4All - Radeon 680M Persistent Compute

## Validation date

2026-11-30

## Environment

- System: GMKtec M7
- CPU: AMD Ryzen 7 PRO 6850H (8 cores, 16 threads)
- GPU: AMD Radeon 680M (RDNA 2 / gfx1035)
- RAM: 32 GiB DDR5-4800
- OS: Windows 11
- Windows GPU driver: 32.0.21045.29003
- OpenCL driver: 3652.0 (PAL,LC)
- Python: 3.13.14
- NumPy: 2.5.5
- PyOpenCL: 2026.1.5
- Git commit: fafb216

## Workload

Persistent FP32 GPU accumulation:

    A = A + B

- Elements: 10,000,000
- Iterations: 100
- Total additions: 1,000,000,000
- Random seed: 42
- Measurement: median of 5 repetitions
- Persistent OpenCL buffers
- Initial upload and final download per repetition
- CPU and GPU warm-up performed

## Results

| Metric | Radeon 680M |
|---|---:|
| CPU NumPy | 341.354 ms |
| GPU kernels | 189.669 ms |
| GPU with transfers | 205.346 ms |
| Kernel speedup | 1.80x |
| End-to-end speedup | 1.66x |
| Maximum absolute error | 0.0 |
| Validation | PASS |

## Derived performance metrics

| Metric | Result |
|---|---:|
| Logical kernel memory traffic | 12 GB |
| Useful host/device transfer volume | 120 MB |
| Effective kernel bandwidth | 63.27 GB/s |
| Kernel arithmetic throughput | 5.27 GFLOP/s |
| End-to-end execution time reduction | 39.84% |

Effective bandwidth represents logical memory traffic,
not directly measured physical DRAM traffic.

## Comparison with Radeon RX 7600

| Metric | RX 7600 | Radeon 680M |
|---|---:|---:|
| CPU NumPy | 263.483 ms | 341.354 ms |
| GPU kernels | 49.176 ms | 189.669 ms |
| GPU with transfers | 63.359 ms | 205.346 ms |
| Kernel speedup | 5.36x | 1.80x |
| End-to-end speedup | 4.16x | 1.66x |
| Maximum absolute error | 0.0 | 0.0 |
| Validation | PASS | PASS |

## Observations

Persistent GPU buffers provide measurable end-to-end
acceleration on both discrete and integrated AMD GPUs.

On the Radeon 680M, the complete GPU workload is
approximately 1.66 times faster than the CPU reference.

The difference between median total execution time and
median kernel time is approximately 15.677 ms.

This difference includes transfers and other execution
overheads and is not an isolated transfer measurement.

## Limitations

- Single system and driver configuration.
- Different CPU platforms in the hardware comparison.
- Standalone OpenCL benchmark.
- Compilation and buffer allocation excluded from timing.
- No explicit zero-copy or SVM implementation.
- CUDA compatibility remains untested.

## Reproduction

    python -m pip install -e ".[opencl,test]"
    python benchmarks/persistent_compute.py

## Related documentation

- [Benchmark source](../../benchmarks/persistent_compute.py)
- [RX 7600 report](rx7600-persistent-compute.md)
- [Radeon 680M First Compute](680m-first-compute.md)

## Conclusion

PASS.

Persistent GPU computation provides measurable acceleration
on the Radeon 680M without hardware-specific modifications
to the benchmark implementation.

---

Cud4All - Your GPU. Your Data. Your Freedom.
