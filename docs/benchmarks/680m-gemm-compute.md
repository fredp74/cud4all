# Cud4All - Radeon 680M GEMM Benchmark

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

FP32 general matrix multiplication:

    C = A @ B

Implementations:

- NumPy CPU matrix multiplication
- Naive OpenCL kernel
- Tiled OpenCL kernel with 16 x 16 workgroups

Matrix sizes:

- 512 x 512
- 1024 x 1024
- 2048 x 2048

Measurements use the median of 5 repetitions.

Inputs are generated using random seed 42.
GPU kernels are warmed up before measurement.
Compilation and buffer allocation are excluded from timing.

## Execution times

All values are in milliseconds.

| Matrix size | CPU | Naive kernel | Naive total | Tiled kernel | Tiled total |
|---|---:|---:|---:|---:|---:|
| 512 | 0.609 | 2.547 | 4.214 | 1.800 | 3.203 |
| 1024 | 3.648 | 21.901 | 25.172 | 6.116 | 8.717 |
| 2048 | 26.932 | 492.001 | 501.560 | 42.726 | 51.517 |

## Arithmetic throughput

All values are in GFLOP/s.

| Matrix size | CPU NumPy | OpenCL Naive | OpenCL Tiled |
|---|---:|---:|---:|
| 512 | 440.42 | 105.40 | 149.09 |
| 1024 | 588.63 | 98.05 | 351.14 |
| 2048 | 637.91 | 34.92 | 402.10 |

Peak measured tiled kernel throughput: 402.10 GFLOP/s.

## Speedup analysis

| Matrix size | Tiled vs Naive | Tiled kernel vs CPU | Tiled total vs CPU |
|---|---:|---:|---:|
| 512 | 1.41x | 0.34x | 0.19x |
| 1024 | 3.58x | 0.60x | 0.42x |
| 2048 | 11.52x | 0.63x | 0.52x |

## Numerical validation

| Matrix size | Naive max error | Tiled max error | Validation |
|---|---:|---:|---|
| 512 | 0.00019836 | 0.00019836 | PASS |
| 1024 | 0.00054932 | 0.00054932 | PASS |
| 2048 | 0.00161743 | 0.00161743 | PASS |

Validation tolerances:

- Relative tolerance: 2e-5
- Absolute tolerance: 1e-4

## Comparison with Radeon RX 7600

Tiled kernel throughput in GFLOP/s:

| Matrix size | RX 7600 | Radeon 680M |
|---|---:|---:|
| 512 | 1409.26 | 149.09 |
| 1024 | 1415.57 | 351.14 |
| 2048 | 1391.61 | 402.10 |

Tiled versus naive kernel speedup:

| Matrix size | RX 7600 | Radeon 680M |
|---|---:|---:|
| 512 | 9.12x | 1.41x |
| 1024 | 3.66x | 3.58x |
| 2048 | 3.89x | 11.52x |

## Observations

The tiled implementation improves GPU performance across
all tested matrix sizes.

For the 2048 x 2048 matrix, tiling reduces kernel execution
time from 492.001 ms to 42.726 ms.

This represents an approximately 91.32 percent reduction
in kernel execution time.

However, NumPy CPU matrix multiplication remains faster
than both GPU implementations for all tested matrix sizes
on this system.

These results motivate further research into:

- Hardware-specific tile sizes
- Register blocking
- Vectorized memory access
- Memory reuse
- Adaptive CPU/GPU backend selection

## Limitations

- Single system and driver configuration.
- Fixed 16 x 16 tile size.
- No hardware-specific kernel autotuning.
- Different CPU platforms in the hardware comparison.
- Standalone OpenCL benchmark, not full Cud4All API.
- FP16 and FP64 performance not tested.
- CUDA compatibility remains untested.

## Reproduction

    python -m pip install -e ".[opencl,test]"
    python benchmarks/gemm_compute.py

## Related documentation

- [Benchmark source](../../benchmarks/gemm_compute.py)
- [RX 7600 GEMM report](rx7600-gemm-compute.md)

## Conclusion

PASS.

Both OpenCL GEMM implementations produce numerically valid
results on the Radeon 680M.

Tiling provides substantial improvements over the naive
GPU implementation, but the CPU remains the preferred
backend for the tested GEMM workloads on this system.

---

Cud4All - Your GPU. Your Data. Your Freedom.
