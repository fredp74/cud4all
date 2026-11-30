<p align="center"><img src="assets/logo.svg" alt="Cud4All" width="320"></p>

# Cud4All
**Your GPU. Your Data. Your Freedom.**

An experimental open-source GPU interoperability project for data science, starting with affordable AMD discrete and integrated GPUs on Windows.

## Status: Genesis (0.0.1)
This release provides a read-only hardware inventory CLI. It does not execute CUDA kernels, install drivers, or establish GPU compute compatibility. The long-term goal is to support existing workloads through native backends and independently implemented compatibility layers where lawful.

## Quick start
Requires Python 3.10+ and pip.

```powershell
python -m pip install -e .
cud4all doctor
cud4all doctor --json
```
On Linux/WSL use `python3` if needed. WSL detection does not prove GPU compute access.

## Development
```shell
python -m unittest discover -s tests -v
```

See [roadmap](ROADMAP.md), [compatibility](COMPATIBILITY.md), [contributing](CONTRIBUTING.md) and [third-party policy](THIRD_PARTY_NOTICES.md).

Apache-2.0 license for original project code. Independent project, not affiliated with NVIDIA or AMD. Third-party marks belong to their owners.

## First Compute Milestone - 2026-11-30

First successful native OpenCL GPU computation.

| Metric | AMD Radeon RX 7600 |
|---|---:|
| FP32 additions | 10,000,000 |
| CPU NumPy | 7.228 ms |
| GPU kernel | 0.465 ms |
| GPU with transfers | 13.435 ms |
| Kernel speedup | 15.54x |
| Effective bandwidth | 258.01 GB/s |
| Maximum error | 0.0 |
| Validation | PASS |

Kernel speedup excludes host-device transfers.
CUDA compatibility remains a research objective.

[Full benchmark report](docs/benchmarks/rx7600-first-compute.md)

[Reproducible benchmark](benchmarks/first_compute.py)

