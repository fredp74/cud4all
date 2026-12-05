"""Experimental FP32 compute array."""

import math
import numpy as np


class Array:

    def __init__(self, backend, data, shape):
        self._backend = backend
        self._data = data
        self._session_managed = False
        self._shape = tuple(shape)
        self._dtype = np.dtype(np.float32)
        self._ndim = len(self._shape)
        self._size = math.prod(self._shape)
        self._nbytes = self._size * 4

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def ndim(self):
        return self._ndim

    @property
    def size(self):
        return self._size

    @property
    def nbytes(self):
        return self._nbytes

    @property
    def backend(self):
        return self._backend.name

    def numpy(self):
        if self.backend == "opencl":
            return self._backend.download(
                self._data, self.shape
            )

        return self._backend.download(self._data)

    def _validate(self, other):
        if not isinstance(other, Array):
            raise TypeError("Expected a Cud4All Array")

        if self._backend is not other._backend:
            raise ValueError(
                "Arrays must belong to the same device instance"
            )

    def _elementwise(self, other, operation):
        self._validate(other)

        if self.shape != other.shape:
            raise ValueError(
                "Elementwise operations require equal shapes"
            )

        op = getattr(self._backend, operation)

        if self.backend == "opencl":
            result = op(
                self._data, other._data, self.shape
            )
        else:
            result = op(self._data, other._data)

        return Array(
            self._backend, result, self.shape
        )

    def _ensure_direct_operation_allowed(self, other):
        if self._session_managed or (
            isinstance(other, Array)
            and other._session_managed
        ):
            raise RuntimeError(
                "Persistent arrays require session.execute()"
            )

    def __add__(self, other):
        self._ensure_direct_operation_allowed(other)
        return self._elementwise(other, "add")

    def __mul__(self, other):
        self._ensure_direct_operation_allowed(other)
        return self._elementwise(other, "multiply")

    def __matmul__(self, other):
        self._ensure_direct_operation_allowed(other)
        return self._matmul(other)

    def _matmul(self, other):
        self._validate(other)

        if self.ndim != 2 or other.ndim != 2:
            raise ValueError(
                "Matrix multiplication requires 2D arrays"
            )

        if self.shape[1] != other.shape[0]:
            raise ValueError("Incompatible matrix shapes")

        shape = (self.shape[0], other.shape[1])

        if math.prod(shape) > 2**31 - 1:
            raise ValueError("Result exceeds supported size")

        if self.backend == "opencl":
            result = self._backend.matmul(
                self._data,
                other._data,
                self.shape,
                other.shape
            )
        else:
            result = self._backend.matmul(
                self._data, other._data
            )

        return Array(self._backend, result, shape)

    def __repr__(self):
        return (
            f"Cud4All.Array(shape={self.shape}, "
            f"dtype={self.dtype}, "
            f"backend='{self.backend}')"
        )
