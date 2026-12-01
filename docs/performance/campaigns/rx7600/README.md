# Cud4All Ignition - Campaign Analytics

## AMD Radeon RX 7600 - RDNA3

**Your GPU. Your Data. Your Freedom.**

| Metric | Result |
|---|---:|
| OpenCL device | gfx1102 |
| Protocol | api-fp32-v2 |
| Precision | float32 |
| Campaigns | 3 |
| Workloads | 24 |
| Repeats per backend | 15 |
| Timed repetitions | 2,160 |
| Raw timing values | 8,640 |
| Python | 3.12.10 |
| NumPy | 2.5.5 |
| Decision margin | 1.10x |

## Policy decisions

| Policy | CPU | OpenCL |
|---|---:|---:|
| performance | 15 | 9 |
| balanced | 20 | 4 |
| latency | 14 | 10 |

## End-to-end performance

![End-to-end performance](charts/01_performance.svg)

[PNG version](charts/01_performance.png)

## Median API speedup

![Median API speedup](charts/02_speedup.svg)

[PNG version](charts/02_speedup.png)

## Worst observed P95

![Worst observed P95](charts/03_latency_p95.svg)

[PNG version](charts/03_latency_p95.png)

## Cross-campaign stability

![Cross-campaign stability](charts/04_stability.svg)

[PNG version](charts/04_stability.png)

## Campaign dispersion

![Campaign dispersion](charts/05_campaign_dispersion.svg)

[PNG version](charts/05_campaign_dispersion.png)

## Adaptive policy decisions

![Adaptive policy decisions](charts/06_policy_matrix.svg)

[PNG version](charts/06_policy_matrix.png)

## Detailed performance results

| Operation | Size | CPU median ms | GPU median ms | Speedup | CPU worst P95 ms | GPU worst P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| add | 1,000 | 0.011 | 0.382 | 0.03x | 0.015 | 0.954 |
| add | 10,000 | 0.019 | 0.377 | 0.05x | 0.026 | 0.508 |
| add | 100,000 | 0.292 | 0.785 | 0.37x | 0.451 | 0.971 |
| add | 1,000,000 | 2.270 | 2.316 | 0.98x | 4.697 | 2.971 |
| add | 5,000,000 | 11.103 | 9.621 | 1.15x | 22.945 | 13.206 |
| add | 10,000,000 | 21.183 | 16.614 | 1.28x | 38.664 | 22.591 |
| multiply | 1,000 | 0.011 | 0.403 | 0.03x | 0.014 | 0.566 |
| multiply | 10,000 | 0.019 | 0.433 | 0.04x | 0.032 | 0.578 |
| multiply | 100,000 | 0.294 | 0.671 | 0.44x | 0.375 | 0.940 |
| multiply | 1,000,000 | 2.424 | 2.290 | 1.06x | 4.810 | 4.255 |
| multiply | 5,000,000 | 10.940 | 9.603 | 1.14x | 22.861 | 12.659 |
| multiply | 10,000,000 | 21.375 | 16.487 | 1.30x | 36.265 | 21.964 |
| chain | 1,000 | 0.046 | 1.274 | 0.04x | 0.081 | 2.340 |
| chain | 10,000 | 0.082 | 1.039 | 0.08x | 0.165 | 2.229 |
| chain | 100,000 | 0.682 | 1.434 | 0.48x | 1.550 | 2.418 |
| chain | 1,000,000 | 14.575 | 3.166 | 4.60x | 30.749 | 4.710 |
| chain | 5,000,000 | 77.942 | 14.960 | 5.21x | 145.470 | 19.181 |
| chain | 10,000,000 | 158.003 | 26.120 | 6.05x | 261.121 | 35.254 |
| matmul | 64 | 0.028 | 0.374 | 0.07x | 0.054 | 0.565 |
| matmul | 128 | 0.134 | 1.229 | 0.11x | 0.168 | 1.443 |
| matmul | 256 | 0.423 | 0.502 | 0.84x | 0.576 | 0.624 |
| matmul | 512 | 1.285 | 1.693 | 0.76x | 1.650 | 2.500 |
| matmul | 1,024 | 8.234 | 3.913 | 2.10x | 11.889 | 6.328 |
| matmul | 2,048 | 48.319 | 22.571 | 2.14x | 55.326 | 57.645 |

## Detailed stability results

| Operation | Size | CPU campaign CV | GPU campaign CV | CPU max internal CV | GPU max internal CV |
|---|---:|---:|---:|---:|---:|
| add | 1,000 | 3.341% | 3.202% | 21.907% | 59.581% |
| add | 10,000 | 2.539% | 9.081% | 16.183% | 13.998% |
| add | 100,000 | 6.318% | 14.990% | 24.452% | 16.147% |
| add | 1,000,000 | 1.594% | 0.392% | 32.172% | 12.143% |
| add | 5,000,000 | 4.868% | 3.466% | 33.247% | 13.534% |
| add | 10,000,000 | 1.515% | 2.185% | 29.527% | 14.337% |
| multiply | 1,000 | 1.881% | 4.016% | 12.550% | 18.987% |
| multiply | 10,000 | 12.383% | 5.747% | 34.424% | 13.496% |
| multiply | 100,000 | 3.076% | 14.503% | 16.373% | 14.323% |
| multiply | 1,000,000 | 36.092% | 7.578% | 29.529% | 27.966% |
| multiply | 5,000,000 | 2.326% | 4.470% | 37.124% | 13.089% |
| multiply | 10,000,000 | 1.051% | 1.657% | 26.947% | 12.065% |
| chain | 1,000 | 27.177% | 38.875% | 33.002% | 10.001% |
| chain | 10,000 | 31.577% | 43.871% | 15.232% | 7.073% |
| chain | 100,000 | 46.847% | 1.239% | 10.691% | 24.719% |
| chain | 1,000,000 | 4.003% | 2.439% | 34.524% | 30.372% |
| chain | 5,000,000 | 2.653% | 1.599% | 28.198% | 10.100% |
| chain | 10,000,000 | 1.615% | 7.526% | 22.357% | 11.184% |
| matmul | 64 | 18.780% | 3.779% | 47.235% | 25.141% |
| matmul | 128 | 1.425% | 5.182% | 16.821% | 9.427% |
| matmul | 256 | 25.792% | 6.236% | 22.385% | 8.527% |
| matmul | 512 | 9.540% | 24.881% | 11.744% | 13.302% |
| matmul | 1,024 | 6.077% | 1.616% | 33.633% | 30.245% |
| matmul | 2,048 | 2.624% | 27.036% | 12.507% | 48.545% |

## Methodology and limitations

- FP32 end-to-end API wall-clock timings.
- Initialization and compilation excluded.
- API allocations and explicit transfers included.
- Reported medians are medians of campaign medians.
- Worst P95 is the maximum individual campaign P95.
- Worst P95 is not a guaranteed latency bound.
- Campaign CV uses sample standard deviation.
- Internal CV measures within-campaign variation.
- Performance compares CPU and GPU medians.
- Balanced compares CPU median with GPU worst P95.
- Latency compares CPU and GPU worst P95.
- Balanced scores are ratios of different timing statistics, not measured speedups.
- Decisions use exact calibrated workloads only.
- Limited campaigns do not establish universal thresholds.
- No new compute workloads are executed by this report.
- Results depend on hardware, drivers and system load.

## Source provenance

Hardware fingerprint: `e165b5716b12b143550d72cfaf8e6a26d82c5c9016d81c7bc0ca8ca29bb2b474`

| Source file | SHA-256 |
|---|---|
| campaign-1.json | `846ba651b604b630e325e3bb0e9fd95e113b0d8ec1643a187d9248c1a083bad1` |
| campaign-2.json | `04e6083723ce9f1603773c16b4db7ea350a7291f6d235ea9bc237d2d38088d8a` |
| campaign-3.json | `49abf6b5bf5556277638cbfc5a5c7b44818add578d7c7e2e0e0255def82d15cf` |

Raw campaigns are retained separately.
Hashes identify the input bytes used for this report.

Generated by Cud4All Campaign Analytics.
