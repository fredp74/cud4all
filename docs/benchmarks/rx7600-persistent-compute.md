# Cud4All - Ignition Persistent Compute

## Test information

- Date: 2026-11-30
- Project: Cud4All
- Development branch: develop/ignition
- Benchmark commit: 42ef2d9
- Operating system: Windows 11
- GPU: AMD Radeon RX 7600
- Architecture: RDNA 3 (gfx1102)
- GPU memory: 8 GB GDDR6
- Backend: OpenCL
- Python: 3.12.10
- NumPy: 2.5.5
- PyOpenCL: 2026.1.5

## Objective

Validate persistent GPU buffers and demonstrate
end-to-end acceleration by chaining computations
without intermediate host-device transfers.

## Workload

- Data type: FP32
- Vector size: 10,000,000 elements
- Iterations: 100
- Total additions: 1,000,000,000
- Benchmark repetitions: 5
- Timing statistic: median
- Random seed: 42
- CPU and GPU buffers reused

## Results

| Metric | Result |
|---|---:|
| CPU NumPy | 263.483 ms |
| GPU kernels | 49.176 ms |
| GPU end-to-end | 63.359 ms |
| Kernel speedup | 5.36x |
| End-to-end speedup | 4.16x |
| Maximum absolute error | 0.0 |
| Numerical validation | PASS |

## Derived metrics

- End-to-end execution time reduction: 75.95%
- Logical kernel memory traffic: 12 GB
- Effective kernel bandwidth: approximately 244 GB/s
- Kernel throughput: approximately 20.33 GFLOP/s
- Useful host-device transfer volume: 120 MB
- Estimated non-kernel time: 22.4%

## Methodology

Two input vectors are uploaded to the GPU.
One hundred accumulation kernels are executed
using persistent OpenCL buffers.
Only the final result is downloaded.

The NumPy reference uses reusable output memory.
GPU kernel timings are obtained from OpenCL
profiling events.

Numerical correctness is checked after every
benchmark repetition.

## Limitations

- Single GPU and single host configuration.
- Host CPU model not recorded.
- GPU compilation and buffer allocation excluded.
- Logical bandwidth is not measured physical DRAM traffic.
- Non-kernel time is estimated from median timings.
- No direct CUDA compatibility demonstrated.
- No matrix multiplication or ML framework tested.
- Results are not directly comparable to Genesis
  because the workload and CPU methodology differ.
- Radeon 680M validation remains pending.

## Reproduction

From the repository root:

    python -m pip install numpy==2.5.5 pyopencl==2026.1.5
    python benchmarks/persistent_compute.py

## Conclusion

Persistent OpenCL buffers enabled a measured
4.16x end-to-end acceleration over NumPy for
this specific iterative FP32 workload.

This experiment establishes a foundation for
the future Cud4All OpenCL compute backend.
