# Persistent Memory Accounting Performance V2

## Overview

The original memory tracker recalculated the sum of all live
array sizes after every new registration.

V2 replaces this approach with incremental counters and weak
reference callbacks while preserving the public API.

## Algorithmic complexity

| Operation | V1 | V2 |
|---|---|---|
| Array registration | O(n) | Amortized O(1) |
| Statistics snapshot | O(n) | O(1) |
| Registering n retained arrays | O(n^2) | Amortized O(n) |

## Experimental environment

- Machine: GMKtec M7
- Processor: AMD Ryzen 7 PRO 6850H
- Integrated GPU: AMD Radeon 680M
- Memory: 32 GB DDR5
- Operating system: Windows 11
- Python: 3.13.14
- Benchmark backend: CPU
- V1 reference commit: 93873fd

## Methodology

Arrays containing one FP32 element were created before timing.
Each repetition used a fresh memory tracker.

Registration time was measured using perf_counter.
All arrays remained alive throughout the timed registration loop.

Five repetitions were performed for each inventory size.
The reported values are medians.

Memory statistics were validated after every repetition.

## Experimental results

| Arrays | V1 median (ms) | V2 median (ms) | Speedup | Reduction |
|---:|---:|---:|---:|---:|
| 100 | 0.606600 | 0.083400 | 7.273x | 86.251% |
| 1000 | 38.284900 | 0.845400 | 45.286x | 97.792% |
| 10000 | 3467.575500 | 10.446700 | 331.930x | 99.699% |

### Registration cost per array

| Arrays | V1 (us) | V2 (us) |
|---:|---:|---:|
| 100 | 6.066000 | 0.834000 |
| 1000 | 38.284900 | 0.845400 |
| 10000 | 346.757550 | 1.044670 |

The measurements are consistent with the expected improvement
in algorithmic complexity.

## Validation

- Memory accounting tests: 38 passed.
- CPU regression suite: 880 passed, 23 skipped.
- CPU and OpenCL regression suite: 925 passed.
- Benchmark statistics validation: PASS.
- No regression detected by the executed tests.

## Limitations

- Results measure Python memory accounting overhead only.
- Results do not represent overall application or GPU speedup.
- V1 and V2 were measured in separate benchmark series.
- Raw timing samples were not archived.
- Array allocation and destruction costs were not benchmarked.
- Callback memory overhead has not been quantified.
- Physical GPU memory consumption is not measured.
- Thread safety is not guaranteed.
- RX 7600 validation remains pending.

## Conclusion

Incremental accounting removes the repeated inventory scan
from the registration path.

For the tested inventory of 10000 retained arrays, median
registration time decreased from approximately 3.47 seconds
to 10.45 milliseconds.

The public memory accounting API remains unchanged.
