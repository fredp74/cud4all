# Cud4All Ignition - Campaign Analytics

## AMD Radeon 680M - RDNA2

**Your GPU. Your Data. Your Freedom.**

| Metric | Result |
|---|---:|
| OpenCL device | gfx1035 |
| Protocol | api-fp32-v2 |
| Precision | float32 |
| Campaigns | 3 |
| Workloads | 24 |
| Repeats per backend | 15 |
| Timed repetitions | 2,160 |
| Raw timing values | 8,640 |
| Python | 3.13.14 |
| NumPy | 2.5.5 |
| Decision margin | 1.10x |

## Policy decisions

| Policy | CPU | OpenCL |
|---|---:|---:|
| performance | 20 | 4 |
| balanced | 22 | 2 |
| latency | 19 | 5 |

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
| add | 1,000 | 0.017 | 0.570 | 0.03x | 0.028 | 1.312 |
| add | 10,000 | 0.024 | 0.581 | 0.04x | 0.069 | 0.724 |
| add | 100,000 | 0.231 | 0.921 | 0.25x | 0.321 | 1.223 |
| add | 1,000,000 | 1.762 | 3.108 | 0.57x | 2.297 | 4.553 |
| add | 5,000,000 | 11.897 | 13.230 | 0.90x | 12.238 | 15.836 |
| add | 10,000,000 | 23.823 | 20.798 | 1.15x | 27.379 | 22.146 |
| multiply | 1,000 | 0.016 | 0.568 | 0.03x | 0.027 | 0.752 |
| multiply | 10,000 | 0.025 | 0.560 | 0.04x | 0.040 | 0.766 |
| multiply | 100,000 | 0.078 | 0.853 | 0.09x | 0.106 | 1.116 |
| multiply | 1,000,000 | 1.731 | 3.200 | 0.54x | 2.318 | 4.507 |
| multiply | 5,000,000 | 11.939 | 13.495 | 0.88x | 13.017 | 15.098 |
| multiply | 10,000,000 | 23.832 | 20.523 | 1.16x | 24.775 | 22.388 |
| chain | 1,000 | 0.059 | 1.554 | 0.04x | 0.068 | 1.824 |
| chain | 10,000 | 0.094 | 1.531 | 0.06x | 0.147 | 1.707 |
| chain | 100,000 | 0.442 | 1.944 | 0.23x | 0.504 | 2.121 |
| chain | 1,000,000 | 9.511 | 11.959 | 0.80x | 16.802 | 12.502 |
| chain | 5,000,000 | 96.186 | 32.591 | 2.95x | 107.911 | 34.833 |
| chain | 10,000,000 | 193.324 | 58.240 | 3.32x | 200.459 | 59.538 |
| matmul | 64 | 0.037 | 0.635 | 0.06x | 0.045 | 0.781 |
| matmul | 128 | 0.134 | 0.628 | 0.21x | 0.160 | 0.947 |
| matmul | 256 | 0.260 | 0.876 | 0.30x | 0.310 | 1.201 |
| matmul | 512 | 1.266 | 3.421 | 0.37x | 1.394 | 3.732 |
| matmul | 1,024 | 4.833 | 9.896 | 0.49x | 6.979 | 11.344 |
| matmul | 2,048 | 34.554 | 56.692 | 0.61x | 44.369 | 58.524 |

## Detailed stability results

| Operation | Size | CPU campaign CV | GPU campaign CV | CPU max internal CV | GPU max internal CV |
|---|---:|---:|---:|---:|---:|
| add | 1,000 | 1.910% | 1.395% | 27.751% | 46.889% |
| add | 10,000 | 10.203% | 2.012% | 80.149% | 13.137% |
| add | 100,000 | 52.160% | 7.038% | 23.378% | 19.883% |
| add | 1,000,000 | 1.649% | 19.403% | 22.517% | 18.955% |
| add | 5,000,000 | 0.052% | 1.197% | 1.384% | 11.770% |
| add | 10,000,000 | 3.264% | 3.093% | 5.590% | 6.127% |
| multiply | 1,000 | 0.977% | 0.553% | 29.031% | 16.849% |
| multiply | 10,000 | 10.048% | 2.596% | 20.492% | 13.868% |
| multiply | 100,000 | 0.516% | 1.141% | 15.189% | 15.730% |
| multiply | 1,000,000 | 0.446% | 2.846% | 23.313% | 17.806% |
| multiply | 5,000,000 | 1.885% | 1.833% | 2.773% | 9.221% |
| multiply | 10,000,000 | 1.297% | 0.718% | 1.815% | 5.397% |
| chain | 1,000 | 1.190% | 2.535% | 5.479% | 8.939% |
| chain | 10,000 | 0.864% | 0.732% | 19.038% | 6.903% |
| chain | 100,000 | 1.521% | 3.152% | 5.876% | 5.139% |
| chain | 1,000,000 | 19.944% | 1.665% | 47.617% | 4.347% |
| chain | 5,000,000 | 0.970% | 1.528% | 4.939% | 3.439% |
| chain | 10,000,000 | 0.999% | 0.179% | 1.511% | 2.007% |
| matmul | 64 | 0.717% | 2.607% | 10.404% | 12.587% |
| matmul | 128 | 3.423% | 2.699% | 9.940% | 19.352% |
| matmul | 256 | 0.674% | 1.231% | 8.981% | 17.584% |
| matmul | 512 | 1.305% | 5.113% | 4.944% | 16.613% |
| matmul | 1,024 | 5.211% | 7.209% | 15.999% | 9.369% |
| matmul | 2,048 | 0.430% | 0.430% | 10.678% | 2.312% |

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

Hardware fingerprint: `3251abb3b9de1fdee8907e22895ef950760f6f7a47d21aa5135ddb29599e7f92`

| Source file | SHA-256 |
|---|---|
| campaign-1.json | `52cb28f1eee60e65fffe29001b15bac80a66406855bd19d182298157ea5c0237` |
| campaign-2.json | `782321caed3a7cb19d880680023a48c34f47a62044384f0e8b244cbdd5262edb` |
| campaign-3.json | `5db6cfb201b51e3274a765d4ecb6d665062dbed4c291ab4b6075b24c83be3ad2` |

Raw campaigns are retained separately.
Hashes identify the input bytes used for this report.

Generated by Cud4All Campaign Analytics.
