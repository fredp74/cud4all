# Roadmap
- 0.0.1: repository, read-only doctor and automated unit tests.
- 0.0.2: collect sanitized reports from the two reference machines; probe backend availability.
- 0.0.3: native GPU vector addition and CPU reference correctness test.
- 0.0.4: matrix benchmarks, explicit backend selection and memory limits.
- 0.1.0: evaluate a minimal CUDA interoperability proof of concept after license review.

HIP, Vulkan, DirectML and ZLUDA are candidates, not implemented backends. Prefer native libraries where appropriate. No silent CPU fallback. Dates and compatibility are not promised.
