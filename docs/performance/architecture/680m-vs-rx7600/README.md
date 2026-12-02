# Cud4All Ignition - Cross-Architecture Analytics

## Radeon 680M - RDNA2 vs Radeon RX 7600 - RDNA3

| Metric | Result |
|---|---:|
| Reference device | gfx1035 |
| Candidate device | gfx1102 |
| Workloads | 24 |
| Precision | FP32 |
| Protocol | api-fp32-v2 |
| Backend | OpenCL |
| Analysis | Offline |

## Comparison summary

| Metric | Reference | Candidate | Ties |
|---|---:|---:|---:|
| Median wins | 1 | 23 | 0 |
| Worst P95 wins | 5 | 19 | 0 |

## Cross-Architecture Performance

![Cross-Architecture Performance](charts/01_performance.svg)

[PNG version](charts/01_performance.png)

## Cross-Architecture Speedup

![Cross-Architecture Speedup](charts/02_speedup.svg)

[PNG version](charts/02_speedup.png)

## Cross-Architecture Worst P95

![Cross-Architecture Worst P95](charts/03_latency_p95.svg)

[PNG version](charts/03_latency_p95.png)

## Cross-Architecture Stability

![Cross-Architecture Stability](charts/04_stability.svg)

[PNG version](charts/04_stability.png)

## Detailed performance results

| Operation | Size | Reference ms | Candidate ms | Median ratio | Reference P95 | Candidate P95 | P95 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| add | 1,000 | 0.570 | 0.382 | 1.49x | 1.312 | 0.954 | 1.37x |
| add | 10,000 | 0.581 | 0.377 | 1.54x | 0.724 | 0.508 | 1.42x |
| add | 100,000 | 0.921 | 0.785 | 1.17x | 1.223 | 0.971 | 1.26x |
| add | 1,000,000 | 3.108 | 2.316 | 1.34x | 4.553 | 2.971 | 1.53x |
| add | 5,000,000 | 13.230 | 9.621 | 1.38x | 15.836 | 13.206 | 1.20x |
| add | 10,000,000 | 20.798 | 16.614 | 1.25x | 22.146 | 22.591 | 0.98x |
| chain | 1,000 | 1.554 | 1.274 | 1.22x | 1.824 | 2.340 | 0.78x |
| chain | 10,000 | 1.531 | 1.039 | 1.47x | 1.707 | 2.229 | 0.77x |
| chain | 100,000 | 1.944 | 1.434 | 1.36x | 2.121 | 2.418 | 0.88x |
| chain | 1,000,000 | 11.959 | 3.166 | 3.78x | 12.502 | 4.710 | 2.65x |
| chain | 5,000,000 | 32.591 | 14.960 | 2.18x | 34.833 | 19.181 | 1.82x |
| chain | 10,000,000 | 58.240 | 26.120 | 2.23x | 59.538 | 35.254 | 1.69x |
| matmul | 64 | 0.635 | 0.374 | 1.70x | 0.781 | 0.565 | 1.38x |
| matmul | 128 | 0.628 | 1.229 | 0.51x | 0.947 | 1.443 | 0.66x |
| matmul | 256 | 0.876 | 0.502 | 1.75x | 1.201 | 0.624 | 1.92x |
| matmul | 512 | 3.421 | 1.693 | 2.02x | 3.732 | 2.500 | 1.49x |
| matmul | 1,024 | 9.896 | 3.913 | 2.53x | 11.344 | 6.328 | 1.79x |
| matmul | 2,048 | 56.692 | 22.571 | 2.51x | 58.524 | 57.645 | 1.02x |
| multiply | 1,000 | 0.568 | 0.403 | 1.41x | 0.752 | 0.566 | 1.33x |
| multiply | 10,000 | 0.560 | 0.433 | 1.29x | 0.766 | 0.578 | 1.33x |
| multiply | 100,000 | 0.853 | 0.671 | 1.27x | 1.116 | 0.940 | 1.19x |
| multiply | 1,000,000 | 3.200 | 2.290 | 1.40x | 4.507 | 4.255 | 1.06x |
| multiply | 5,000,000 | 13.495 | 9.603 | 1.41x | 15.098 | 12.659 | 1.19x |
| multiply | 10,000,000 | 20.523 | 16.487 | 1.24x | 22.388 | 21.964 | 1.02x |

## Detailed stability results

| Operation | Size | Reference CV | Candidate CV | Median winner | P95 winner |
|---|---:|---:|---:|---|---|
| add | 1,000 | 1.395% | 3.202% | candidate | candidate |
| add | 10,000 | 2.012% | 9.081% | candidate | candidate |
| add | 100,000 | 7.038% | 14.990% | candidate | candidate |
| add | 1,000,000 | 19.403% | 0.392% | candidate | candidate |
| add | 5,000,000 | 1.197% | 3.466% | candidate | candidate |
| add | 10,000,000 | 3.093% | 2.185% | candidate | reference |
| chain | 1,000 | 2.535% | 38.875% | candidate | reference |
| chain | 10,000 | 0.732% | 43.871% | candidate | reference |
| chain | 100,000 | 3.152% | 1.239% | candidate | reference |
| chain | 1,000,000 | 1.665% | 2.439% | candidate | candidate |
| chain | 5,000,000 | 1.528% | 1.599% | candidate | candidate |
| chain | 10,000,000 | 0.179% | 7.526% | candidate | candidate |
| matmul | 64 | 2.607% | 3.779% | candidate | candidate |
| matmul | 128 | 2.699% | 5.182% | reference | reference |
| matmul | 256 | 1.231% | 6.236% | candidate | candidate |
| matmul | 512 | 5.113% | 24.881% | candidate | candidate |
| matmul | 1,024 | 7.209% | 1.616% | candidate | candidate |
| matmul | 2,048 | 0.430% | 27.036% | candidate | candidate |
| multiply | 1,000 | 0.553% | 4.016% | candidate | candidate |
| multiply | 10,000 | 2.596% | 5.747% | candidate | candidate |
| multiply | 100,000 | 1.141% | 14.503% | candidate | candidate |
| multiply | 1,000,000 | 2.846% | 7.578% | candidate | candidate |
| multiply | 5,000,000 | 1.833% | 4.470% | candidate | candidate |
| multiply | 10,000,000 | 0.718% | 1.657% | candidate | candidate |

## Methodology and limitations

- FP32 end-to-end OpenCL API wall-clock timings.
- Initialization and compilation excluded.
- API allocations and explicit transfers included.
- Medians are medians of campaign medians.
- Worst P95 is the maximum individual campaign P95.
- Worst P95 is not a guaranteed latency bound.
- CV measures dispersion across campaign medians.
- Ratios divide reference time by candidate time.
- Ratios above 1.0 favor the candidate.
- Winners use exact comparisons without a decision margin.
- Small differences may not be practically significant.
- Matching protocols, seeds and repetition counts required.
- Results compare complete system configurations.
- CPU, memory, drivers and system load may affect results.
- Architecture-specific causality is not established.
- No new compute benchmarks are executed.
- Cross-machine numerical reproducibility validated for these datasets on Python 3.12.10 and 3.13.14.
- See [Cross-Machine Reproducibility V1](../../REPRODUCIBILITY.md) for experimental evidence.

## Source provenance

| Role | Portable bundle | SHA-256 |
|---|---|---|
| Reference | 680m-portable-v1.json | `e4310a530db1d03a18f83d4638fa2dcec07fb033e28af2dccdcfc4ea81a6df2c` |
| Candidate | rx7600-portable-v1.json | `a0414f7f7beb8b14cb612e312ed24f5b1f8115478d92c878e22421d334597899` |

Source bundles are retained separately.
Hashes identify the portable bundle bytes.
Hashes do not establish source authenticity.

Generated by Cud4All Cross-Architecture Analytics.
