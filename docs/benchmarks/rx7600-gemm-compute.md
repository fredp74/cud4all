# Cud4All - Ignition GEMM Benchmark

## Test information

- Date: 2026-11-30
- GPU: AMD Radeon RX 7600
- Architecture: RDNA 3 (gfx1102)
- Operating system: Windows 11
- Backend: OpenCL
- Python: 3.12.10
- NumPy: 2.5.5
- PyOpenCL: 2026.1.5
- Precision: FP32
- Tile size: 16 x 16
- Repetitions: 5
- Timing statistic: median
- Random seed: 42

## Objective

Validate GPU matrix multiplication and compare
a naive OpenCL kernel with a tiled implementation
using local GPU memory.

## Execution times

All values are in milliseconds.

| Matrix size | CPU | Naive kernel | Naive total | Tiled kernel | Tiled total |
|---|---:|---:|---:|---:|---:|
| 512 | 0.835 | 1.736 | 2.662 | 0.190 | 1.189 |
| 1024 | 5.187 | 5.547 | 7.571 | 1.517 | 3.536 |
| 2048 | 23.757 | 48.010 | 55.198 | 12.345 | 19.506 |

## Throughput

All values are in GFLOP/s.

| Matrix size | CPU NumPy | OpenCL Naive | OpenCL Tiled |
|---|---:|---:|---:|
| 512 | 321.52 | 154.60 | 1409.26 |
| 1024 | 414.00 | 387.14 | 1415.57 |
| 2048 | 723.13 | 357.84 | 1391.61 |

## Speedup

| Matrix size | Tiled vs Naive kernel | Tiled vs CPU kernel | Tiled vs CPU total |
|---|---:|---:|---:|
| 512 | 9.12x | 4.38x | 0.70x |
| 1024 | 3.66x | 3.42x | 1.47x |
| 2048 | 3.89x | 1.92x | 1.22x |

## Numerical validation

| Matrix size | Maximum absolute error | Status |
|---|---:|---|
| 512 | 0.00019836 | PASS |
| 1024 | 0.00054932 | PASS |
| 2048 | 0.00161743 | PASS |

Both GPU kernels passed validation against NumPy.

Validation tolerances:

- Relative tolerance: 2e-5
- Absolute tolerance: 1e-4

## Key findings

- Peak measured throughput: 1415.57 GFLOP/s.
- Tiled throughput remained close to 1.4 TFLOP/s.
- Maximum tiled kernel improvement: 9.12x.
- Maximum end-to-end CPU speedup: 1.47x.
- GPU acceleration depends on workload size.
- Local memory tiling significantly improved performance.

## Limitations

- Single GPU and host configuration.
- CPU model and BLAS thread count not recorded.
- GPU compilation and buffer allocation excluded.
- Only square matrices divisible by 16 tested.
- Only positive random FP32 inputs tested.
- NumPy FP32 used as the numerical reference.
- No comparison with rocBLAS or CLBlast.
- No direct CUDA compatibility demonstrated.
- Radeon 680M validation remains pending.

## Reproduction

    python -m pip install numpy==2.5.5 pyopencl==2026.1.5
    python benchmarks/gemm_compute.py

## Conclusion

Cud4All successfully validated naive and tiled
OpenCL matrix multiplication on AMD RDNA 3.

The tiled implementation exceeded 1.4 TFLOP/s
at its best measured matrix size and achieved
end-to-end acceleration over NumPy for the
1024 and 2048 matrix sizes tested.

These results provide a foundation for the
future reusable Cud4All compute backend.
