"""Experimental persistent compute session."""

from .device import device
from .array import Array


class PersistentSession:
    """Keep compute arrays on a single backend."""

    def __init__(self, backend="cpu"):
        self._device = device(backend)

    @property
    def backend(self):
        return self._device.backend

    @property
    def name(self):
        return self._device.name

    def upload(self, data):
        return self._device.array(data)

    def _validate(self, array):
        if not isinstance(array, Array):
            raise TypeError("Expected a Cud4All Array")

        if array._backend is not self._device._backend:
            raise ValueError(
                "Array belongs to another session"
            )

    def execute(self, operation, a, b):
        self._validate(a)
        self._validate(b)

        if operation == "add":
            return a + b

        if operation == "multiply":
            return a * b

        if operation == "matmul":
            return a @ b

        raise ValueError("Unsupported operation")

    def download(self, array):
        self._validate(array)
        return array.numpy()

    def synchronize(self):
        self._device.synchronize()
