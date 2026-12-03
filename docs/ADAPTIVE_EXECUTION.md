# Adaptive Execution Engine Alpha V1

## Overview

Cud4All provides adaptive CPU and OpenCL execution
using validated local calibration campaigns.

Supported operations:

- Addition
- Multiplication
- Chained operations
- Square matrix multiplication

## Usage

~~~python
from cud4all.execution import AdaptiveExecutionEngine

engine = AdaptiveExecutionEngine(
    campaign_paths,
    policy="balanced",
    system_check_interval=5.0,
)

result = engine.execute("add", a, b)

print(result.decision)
print(result.executed_backend)
print(result.fallback_reason)

output = result.numpy()
~~~

## Execution policies

- performance: median execution performance.
- balanced: CPU median versus GPU worst P95.
- latency: worst P95 comparison.

Uncalibrated workload sizes use the CPU.

## Hybrid Hardware Guard V1

Strict validation remains the default.

- system_check_interval=0.0: full hardware inspection.
- system_check_interval=5.0: temporary system information cache.

Both modes refresh the OpenCL inventory and validate
the hardware fingerprint and selected GPU identity
before GPU execution.

The hybrid mode refreshes system information when
the configured interval expires and GPU execution
is requested.

Caught GPU exceptions invalidate the system cache
and cached GPU backend.

Recoverable GPU failures trigger CPU fallback.
Unexpected execution errors propagate.

## RX 7600 experimental results

Date: 2026-12-03

Policy: balanced

System cache interval: 5 seconds.

Each series contains 30 timed repetitions per
workload and validation mode.

| Workload | Series | Strict ms | Hybrid ms | Reduction |
|---|---:|---:|---:|---:|
| Chain 1000000 | 1 | 4.9996 | 3.3376 | 33.24% |
| Chain 1000000 | 2 | 5.0073 | 3.3313 | 33.47% |
| Matmul 1024 | 1 | 5.8270 | 4.0114 | 31.16% |
| Matmul 1024 | 2 | 5.5926 | 4.0224 | 28.08% |

- Timed executions: 240.
- Numerical comparisons: 120/120 PASS.
- Mean reduction across chain series: 33.36%.
- Mean reduction across matmul series: 29.62%.

Reported timings are medians.
Initialization and final result copying are excluded.

## Automated validation

| Test suite | Passed | Duration |
|---|---:|---:|
| Adaptive execution and hardware guard | 96 | 0.43 s |
| Full CPU suite | 810 | 29.06 s |
| Full CPU and OpenCL suite | 832 | 29.22 s |

## Limitations

- Alpha implementation.
- Local compatible calibration campaigns are required.
- FP32 workloads only.
- Equal input shapes are required.
- No automatic interpolation for uncalibrated sizes.
- Hybrid mode delays detection of system changes.
- No background hardware monitoring.
- No guaranteed recovery from driver hangs.
- Thread safety is not guaranteed.
- Planner estimates exclude adaptive execution overhead.
- Numerical equivalence is experimentally validated,
  not verified automatically for every execution.
- Physical hardware replacement is not yet validated.
- Radeon 680M execution validation is documented below.
- Long-duration cache performance remains unverified.
- Results are specific to the tested configuration
  and workloads.

## Radeon 680M experimental validation

Date: 2026-12-03

Validated revision: 0c0bb4f

Hardware: GMKtec M7, Ryzen 7 PRO 6850H,
Radeon 680M (gfx1035), 32 GB DDR5.

Python: 3.13.14.

### Automated validation

- CPU suite: 810 passed in 51.33 s.
- CPU and OpenCL suite: 832 passed in 46.24 s.

### Adaptive execution

- Operation: chain.
- Elements: 10000000.
- Iterations: 10.
- Policy: balanced.
- Planned backend: OpenCL.
- Executed backend: OpenCL.
- GPU: gfx1035.
- Fallback: none.
- Maximum absolute error: 0.0.

### Real cache expiration

- System cache interval: 2 seconds.
- Delay between executions: 2.1 seconds.
- System inspections: 2.
- OpenCL inspections: 2.
- GPU execution: PASS.
- Numerical validation: PASS.

### Hybrid performance

System cache interval: 5 seconds.

| Series | Strict ms | Hybrid ms | Saved ms | Reduction |
|---|---:|---:|---:|---:|
| 1 | 62.0668 | 59.6694 | 2.3974 | 3.86% |
| 2 | 63.3251 | 61.6345 | 1.6906 | 2.67% |

- Mean absolute reduction: 2.0440 ms.
- Mean relative reduction: 3.27%.
- Timed executions: 120.
- Numerical validations: 120/120 PASS.

Each series uses 30 repetitions per mode,
with alternating execution order.

Timings are medians. Numerical validation
is performed outside the timed interval.

### Experimental limitations

- Two benchmark series only.
- Raw timing samples were not archived.
- Different workload sizes prevent direct
  architectural performance comparisons.
- Long-duration cache behavior remains unverified.
- Physical hardware replacement remains untested.
