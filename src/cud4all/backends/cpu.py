"""NumPy CPU compute backend."""

import numpy as np


class CPUBackend:
    name = "cpu"
    device_name = "NumPy CPU"

    def upload(self, data):
        return np.array(
            data,
            dtype=np.float32,
            order="C",
            copy=True
        )

    def download(self, data):
        return data.copy()

    def add(self, a, b):
        return np.add(a, b)

    def multiply(self, a, b):
        return np.multiply(a, b)

    def matmul(self, a, b):
        return np.matmul(a, b)

    def synchronize(self):
        pass
