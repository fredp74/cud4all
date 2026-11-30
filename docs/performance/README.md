<p align="center"><img src="../../assets/logo.svg" alt="Cud4All" width="280"></p>

# Cud4All Performance Analytics

**Your GPU. Your Data. Your Freedom.**

Reproducible performance measurements for the Cud4All compute engine.

## Hardware reports

| GPU | Architecture | API validation | Report |
|---|---|---|---|
| AMD Radeon 680M | RDNA 2 | 24/24 PASS | [Performance report](680m-api-performance.md) |
| AMD Radeon RX 7600 | RDNA 3 | Planned | Pending |

## Radeon 680M - Performance overview

![Peak API speedup](charts/680m-peak.svg)

![Vector operation speedup](charts/680m-speedup.svg)

![Adaptive compute performance map](charts/680m-heatmap.svg)

![Matrix multiplication](charts/680m-gemm.svg)

![GPU execution breakdown](charts/680m-transfers.svg)

## Reproduce the benchmarks

Install the optional compute and reporting dependencies:

~~~bash
python -m pip install -e ".[opencl,reports]"
~~~

Run the API benchmark:

~~~bash
python benchmarks/api_compute.py --repeats 5 --output benchmarks/results/680m-api-compute.json
~~~

Generate the visual report:

~~~bash
python tools/generate_report.py benchmarks/results/680m-api-compute.json --gpu "AMD Radeon 680M" --slug 680m
~~~

Use a different output filename, GPU name and slug when
benchmarking another device.

## Visual identity

- Cud4All Red: #DC3636
- Cud4All Grey: #777777
- Analytics background: #191B1F
- Vector graphics: SVG
- Original Cud4All logo embedded in every chart

## Scientific principles

- Reproducible benchmark protocols.
- Numerical validation before accepting results.
- Explicit CPU and GPU comparisons.
- End-to-end measurements including memory transfers.
- Transparent reporting of performance limitations.
- Raw JSON data available for independent analysis.

Measured backend winners are not universal selection rules.

## Roadmap

- [x] API performance benchmark
- [x] JSON benchmark results
- [x] Automated SVG report generation
- [x] Radeon 680M performance report
- [ ] Radeon RX 7600 performance report
- [ ] RDNA 2 versus RDNA 3 visual comparison
- [ ] Statistical performance analysis
- [ ] Hardware-specific calibration profiles
- [ ] Adaptive backend selection

---

*Cud4All - Open-source computing. Reproducible science.*