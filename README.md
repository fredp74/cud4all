<p align="center"><img src="assets/logo.svg" alt="Cud4All" width="320"></p>

# Cud4All - Ignition

**Your GPU. Your Data. Your Freedom.**

![Stage](https://img.shields.io/badge/stage-Alpha-orange)
![Milestone](https://img.shields.io/badge/milestone-v0.0.2--alpha.2-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCL](https://img.shields.io/badge/OpenCL-Enabled-red)
![Tests](https://img.shields.io/badge/local%20tests-96%2F96%20executions-brightgreen)
[![CI](https://github.com/fredp74/cud4all/actions/workflows/ci.yml/badge.svg?branch=develop/ignition)](https://github.com/fredp74/cud4all/actions)

![RDNA 2](https://img.shields.io/badge/RDNA%202-Validated-brightgreen)
![RDNA 3](https://img.shields.io/badge/RDNA%203-Validated-brightgreen)
![CI Matrix](https://img.shields.io/badge/CI%20matrix-8%2F8-brightgreen)

## Our vision

Cud4All is an experimental open-source GPU computing and
interoperability project for Data Science, scientific computing
and numerical workloads.

Starting with affordable AMD discrete and integrated GPUs,
our ambition is to make accelerated computing more accessible
through a unified Python API and multiple compute backends.

Your hardware should not dictate your ability to innovate.

The long-term goal is to support existing workloads through
native backends and independently implemented compatibility
layers where lawful.

Cud4All is not currently a CUDA-compatible runtime or a
drop-in CUDA replacement.

## Status: Ignition Alpha 2

**Development milestone: v0.0.2-alpha.2**

Genesis introduced hardware diagnostics and demonstrated
our first successful native OpenCL GPU computation.

Ignition introduces a functional CPU and GPU compute engine.

Ignition Alpha 2 extends hardware validation across
AMD RDNA 2 and RDNA 3 architectures.

- Radeon RX 7600 and Radeon 680M validated
- 96/96 combined initial local test executions passed
- Eight Windows and Ubuntu CPU CI environments validated
- Python 3.10, 3.11, 3.12 and 3.13
- Six successful benchmark suite executions
- Seven technical benchmark reports

### Implemented features

- Hardware diagnostics with JSON output
- Unified Python compute API
- NumPy CPU backend
- Native OpenCL GPU backend
- AMD GPU selection
- FP32 numerical arrays
- Device-resident intermediate arrays
- Element-wise addition and multiplication
- Chained numerical operations
- Tiled matrix multiplication
- Rectangular matrix support
- Explicit memory transfers
- Device synchronization
- Numerical correctness validation
- Automated CPU and GPU tests
- Optional package dependencies
- Windows and Linux CPU CI validation

## Architecture

```text
              Python Application
                      |
                Cud4All API
                      |
               Device / Array
                      |
          +-----------+-----------+
          |                       |
      CPU Backend           OpenCL Backend
          |                       |
        NumPy              OpenCL Runtime
          |                       |
         CPU                      GPU
```

The modular architecture provides a foundation for future
compute backends.

## Quick start

Requires Python 3.10+ and pip.

Clone the Ignition development branch:

```bash
git clone -b develop/ignition https://github.com/fredp74/cud4all.git
cd cud4all
python -m venv .venv
```

### Windows

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[opencl,test]"
```

### Linux

```bash
.venv/bin/python -m pip install -e ".[opencl,test]"
```

A compatible OpenCL runtime and GPU driver are required
for GPU computing.

Cud4All does not install GPU drivers.

### Optional dependencies

| Installation | Features |
|---|---|
| `pip install .` | Hardware diagnostics |
| `pip install ".[cpu]"` | CPU computing |
| `pip install ".[opencl]"` | OpenCL computing |
| `pip install ".[test]"` | CPU testing |
| `pip install ".[opencl,test]"` | GPU development and testing |

The package version remains 0.0.1 during development
of the Ignition milestone.

## Hardware diagnostics

```bash
cud4all doctor
cud4all doctor --json
```

Run these commands from an activated virtual environment.

On Linux/WSL, use `python3` if needed.

WSL detection does not prove GPU compute access.
Hardware discovery alone does not establish compute compatibility.

## Python API

### GPU computing

```python
import cud4all as ca

gpu = ca.device("opencl")

a = gpu.array([1, 2, 3])
b = gpu.array([4, 5, 6])

c = (a + b) * b

print(c.numpy())
```

Expected output:

```text
[20. 35. 54.]
```

### CPU computing

The same API works with the CPU backend:

```python
import cud4all as ca

cpu = ca.device("cpu")

a = cpu.array([1, 2, 3])
b = cpu.array([4, 5, 6])

print((a + b).numpy())
```

### Matrix multiplication

```python
import cud4all as ca

gpu = ca.device("opencl")

a = gpu.array([[1, 2], [3, 4]])
b = gpu.array([[5, 6], [7, 8]])

c = a @ b

print(c.numpy())
```

Expected output:

```text
[[19. 22.]
 [43. 50.]]
```

Intermediate arrays remain on the selected device.
Calling `.numpy()` retrieves the result to host memory.

## Performance benchmarks

Initial benchmarks were performed on November 30, 2026,
using an AMD Radeon RX 7600 under Windows 11.

### First Compute — Genesis

10 million FP32 vector additions.

| Metric | Result |
|---|---:|
| CPU NumPy | 7.228 ms |
| GPU kernel | 0.465 ms |
| GPU with transfers | 13.435 ms |
| Kernel speedup | 15.54x |
| End-to-end speedup | 0.54x |
| Effective kernel bandwidth | 258.01 GB/s |
| Maximum absolute error | 0.0 |
| Validation | PASS |

[Full benchmark report](docs/benchmarks/rx7600-first-compute.md)
|
[Reproducible benchmark](benchmarks/first_compute.py)

### Persistent Compute — Ignition

100 consecutive accumulation operations on 10 million
FP32 elements using persistent GPU buffers.

| Metric | Result |
|---|---:|
| CPU NumPy | 263.483 ms |
| GPU kernels | 49.176 ms |
| GPU with transfers | 63.359 ms |
| Kernel speedup | 5.36x |
| End-to-end speedup | 4.16x |
| Maximum absolute error | 0.0 |
| Validation | PASS |

[Full benchmark report](docs/benchmarks/rx7600-persistent-compute.md)
|
[Reproducible benchmark](benchmarks/persistent_compute.py)

### GEMM — Ignition

FP32 tiled matrix multiplication.

| Matrix size | GPU GFLOP/s | Kernel speedup | End-to-end speedup |
|---|---:|---:|---:|
| 512 x 512 | 1409.26 | 4.38x | 0.70x |
| 1024 x 1024 | 1415.57 | 3.42x | 1.47x |
| 2048 x 2048 | 1391.61 | 1.92x | 1.22x |

**Peak measured kernel performance: 1.416 TFLOP/s.**

All tested matrix configurations passed numerical validation.

[Full benchmark report](docs/benchmarks/rx7600-gemm-compute.md)
|
[Reproducible benchmark](benchmarks/gemm_compute.py)

### Radeon 680M - RDNA 2 validation

Validated on GMKtec M7 with AMD Ryzen 7 PRO 6850H,
32 GiB DDR5-4800 and Python 3.13.14.

| Metric | RX 7600 | Radeon 680M |
|---|---:|---:|
| Automated tests | 48/48 | 48/48 |
| Benchmark suites | 3/3 PASS | 3/3 PASS |
| First Compute kernel speedup | 15.54x | 4.93x |
| Effective kernel bandwidth | 258.01 GB/s | 63.10 GB/s |
| Persistent Compute end-to-end speedup | 4.16x | 1.66x |
| Peak tiled GEMM throughput | 1415.57 GFLOP/s | 402.10 GFLOP/s |

**96/96 combined automated test executions passed.**

The same compute engine and benchmark implementations
were validated on both RDNA 2 and RDNA 3.

On the Radeon 680M, persistent GPU computation outperforms
the CPU reference, while NumPy remains faster for the
tested matrix multiplication workloads.

These results motivate adaptive backend selection,
memory management and hardware-specific kernel optimization.

#### Radeon 680M benchmark reports

- [First Compute](docs/benchmarks/680m-first-compute.md)
- [Persistent Compute](docs/benchmarks/680m-persistent-compute.md)
- [GEMM](docs/benchmarks/680m-gemm-compute.md)
- [RDNA 2 vs RDNA 3 comparison](docs/benchmarks/rdna2-vs-rdna3.md)

### Benchmark limitations

These measurements come from standalone OpenCL benchmarks,
not the complete Cud4All Python API.

Kernel speedup excludes host-device transfers.
End-to-end measurements include the transfers specified
in each benchmark report.

The benchmarks use different workloads and measurement
methodologies and should not be directly compared as
equivalent operations.

Performance depends on hardware, drivers, memory transfers
and workload characteristics.

## Hardware compatibility

| Hardware | Architecture | Platform | Status |
|---|---|---|---|
| Radeon RX 7600 | RDNA 3 / gfx1102 | Windows 11 | Validated |
| Radeon 680M | RDNA 2 / gfx1035 | Windows 11 | Validated |
| Radeon 680M | RDNA 2 / gfx1035 | Debian WSL | Planned |
| Other AMD GPUs | Various | Windows / Linux | Not tested |
| Intel GPUs | Various | OpenCL | Not tested |
| NVIDIA GPUs | Various | OpenCL | Not tested |

Validation applies only to implemented operations and
tested configurations.

See [COMPATIBILITY.md](COMPATIBILITY.md) for additional
compatibility information.

## Automated testing

Local validation on two physical Windows 11 systems: Radeon RX 7600 with Python 3.12.10 and Radeon 680M with Python 3.13.14. Both systems passed all 48 tests.

| Test category | Result |
|---|---:|
| CPU compute engine | 22/22 |
| OpenCL compute engine | 22/22 |
| Genesis diagnostics | 3/3 |
| Unknown backend validation | 1/1 |
| Total | 48/48 |

### CPU tests

```bash
python -m pytest -v
```

### GPU tests on Windows

```powershell
$env:CUD4ALL_TEST_OPENCL = "1"
python -m pytest -v
Remove-Item Env:CUD4ALL_TEST_OPENCL
```

### GPU tests on Linux

```bash
CUD4ALL_TEST_OPENCL=1 python -m pytest -v
```

### Continuous integration

GitHub Actions is configured for CPU testing across
eight environments:

| Operating system | Python versions |
|---|---|
| Windows | 3.10, 3.11, 3.12, 3.13 |
| Linux | 3.10, 3.11, 3.12, 3.13 |

GPU validation is currently performed on physical hardware.

[View GitHub Actions](https://github.com/fredp74/cud4all/actions)

## Compute backend roadmap

| Backend | Status |
|---|---|
| NumPy CPU | Implemented |
| OpenCL | Implemented - Alpha |
| Vulkan Compute | Planned research |
| HIP / ROCm | Planned research |
| DirectML | Planned research |
| ZLUDA interoperability | Experimental research |
| CUDA interoperability | Long-term research |

Future backends are research objectives, not guaranteed
compatibility commitments.

## Development roadmap

### Genesis - v0.0.1

- [x] Project foundation
- [x] Hardware diagnostics
- [x] AMD GPU discovery
- [x] First native OpenCL computation
- [x] Initial performance benchmark

### Ignition - v0.0.2

- [x] Persistent GPU buffers
- [x] Tiled matrix multiplication
- [x] CPU backend
- [x] OpenCL backend
- [x] Unified Python API
- [x] Automated CPU and GPU tests
- [x] Optional package dependencies
- [x] GitHub Actions configuration
- [x] Cross-platform CI validation
- [x] Radeon 680M validation
- [ ] Python API performance benchmarks
- [ ] Public Ignition release

### Future research

- Automatic backend selection
- Additional numerical data types
- Advanced mathematical operations
- Memory management and buffer pooling
- Asynchronous execution
- Data Science framework integration
- Multi-backend interoperability
- Hardware-independent compute abstractions

See [ROADMAP.md](ROADMAP.md).

## Development milestones

| Tag | Milestone |
|---|---|
| [v0.0.1-first-compute](https://github.com/fredp74/cud4all/tree/v0.0.1-first-compute) | Genesis |
| [v0.0.2-alpha.1](https://github.com/fredp74/cud4all/tree/v0.0.2-alpha.1) | Ignition Alpha 1 |
| [v0.0.2-alpha.2](https://github.com/fredp74/cud4all/tree/v0.0.2-alpha.2) | Ignition Alpha 2 - Cross-Architecture Validation |

## Performance Analytics

Cud4All includes an automated performance reporting toolkit
with reproducible JSON measurements and branded SVG charts.

![Cud4All Radeon 680M API performance](docs/performance/charts/680m-peak.svg)

![Cud4All adaptive compute performance map](docs/performance/charts/680m-heatmap.svg)

The Radeon 680M achieved up to 3.32x end-to-end acceleration
for chained FP32 operations through the Cud4All Python API.

All 24 benchmark configurations passed numerical validation.

[Explore Cud4All Performance Analytics](docs/performance/README.md)


### Cross-Architecture API Performance

Cud4All Performance Analytics validates the compute engine
across AMD RDNA 2 and RDNA 3 hardware.

| Metric | Radeon 680M | Radeon RX 7600 |
|---|---:|---:|
| API configurations | 24/24 PASS | 24/24 PASS |
| Addition peak | 1.13x | 1.14x |
| Multiplication peak | 1.21x | 1.27x |
| Chained operations peak | 3.32x | 6.01x |
| Matrix multiplication peak | 0.59x | 2.23x |
| GPU winning configurations | 4/24 | 8/24 |

![Cross-architecture performance](docs/performance/charts/rdna-peak-comparison.svg)

![Chained operation scaling](docs/performance/charts/rdna-chain-comparison.svg)

![Adaptive backend selection](docs/performance/charts/rdna-backend-heatmap.svg)

Speedups include API allocations and host-device transfers
and are relative to each system's own CPU.

- [Radeon 680M report](docs/performance/680m-api-performance.md)
- [Radeon RX 7600 report](docs/performance/rx7600-api-performance.md)
- [Full cross-architecture comparison](docs/performance/rdna-api-comparison.md)

## Contributing

Cud4All welcomes developers, researchers, Data Scientists
and GPU computing enthusiasts interested in open computing
ecosystems.

Contributions are welcome in:

- Hardware compatibility testing
- OpenCL kernel optimization
- Numerical computing
- Alternative GPU backends
- Performance benchmarking
- Documentation
- Automated testing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Project documentation

- [Development roadmap](ROADMAP.md)
- [Hardware compatibility](COMPATIBILITY.md)
- [Contribution guidelines](CONTRIBUTING.md)
- [Third-party policy](THIRD_PARTY_NOTICES.md)

## License and independence

Apache-2.0 license for original project code.

Cud4All is an independent project, not affiliated with
NVIDIA, AMD, Intel, Microsoft or the Khronos Group.

Third-party marks belong to their respective owners.

No proprietary CUDA libraries are distributed as part
of this project.

Interoperability research must respect applicable laws,
licenses and third-party rights.

## Experimental software

Cud4All is currently in early Alpha development.

The API may change. Current numerical operations are
limited to FP32 arrays and a small set of mathematical
operators.

CUDA compatibility remains a research objective.

---

**Cud4All - From Genesis to Ignition.**

**Your GPU. Your Data. Your Freedom.**

*One API. Multiple backends. Towards hardware-independent computing.*
