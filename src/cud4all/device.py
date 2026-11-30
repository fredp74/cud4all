"""Cud4All compute device interface."""


class Device:

    def __init__(self, backend="cpu"):

        if backend == "cpu":
            from .backends.cpu import CPUBackend
            self._backend = CPUBackend()

        elif backend == "opencl":
            from .backends.opencl import OpenCLBackend
            self._backend = OpenCLBackend()

        else:
            raise ValueError(
                f"Unsupported backend: {backend}"
            )

    @property
    def backend(self):
        return self._backend.name

    @property
    def name(self):
        return self._backend.device_name

    def array(self, data):
        import numpy as np
        from .array import Array

        host = np.asarray(data, dtype=np.float32)

        if host.ndim == 0:
            raise ValueError("Scalar arrays are not supported")

        if host.size == 0:
            raise ValueError("Empty arrays are not supported")

        if host.size > 2**31 - 1:
            raise ValueError("Array exceeds supported size")

        host = np.ascontiguousarray(host)

        return Array(
            self._backend,
            self._backend.upload(host),
            host.shape
        )

    def synchronize(self):
        self._backend.synchronize()

    def __repr__(self):
        return (
            f"Cud4All.Device(backend='{self.backend}', "
            f"name='{self.name}')"
        )


def device(backend="cpu"):
    return Device(backend)
