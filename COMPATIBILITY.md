# Compatibility matrix
| Hardware | OS | Target | Doctor | GPU compute | CUDA interoperability |
|---|---|---|---|---|---|
| RX 7600 8 GB | Windows 11 | gfx1102 | Pending | Pending | Pending |
| Ryzen 7 PRO 6850H / Radeon 680M, 32 GB DDR5-4800 | Windows 11 | gfx1035 | Pending | Pending | Pending |
| Same APU | Debian on WSL | gfx1035 (host) | Pending | Pending | Pending |

Pending means no validated physical-device test. Record driver, OS, backend version, correctness and performance before marking support. Integrated graphics use shared memory; installed RAM is not available VRAM.
