"""Experimental persistent compute session."""

from .device import device
from .array import Array
from .memory import MemoryTracker
from .budget import MemoryBudget


class PersistentSession:
    """Keep compute arrays on a single backend."""

    def __init__(self, backend="cpu", *, memory_limit_bytes=None):
        self._budget = MemoryBudget(memory_limit_bytes)
        self._device = device(backend)
        self._closed = False
        self._memory = MemoryTracker()

    @property
    def backend(self):
        return self._device.backend

    @property
    def name(self):
        return self._device.name

    @property
    def memory_stats(self):
        return self._memory.snapshot()

    @property
    def memory_limit_bytes(self):
        return self._budget.limit_bytes

    @property
    def memory_available_bytes(self):
        return self._budget.available_bytes(
            self.memory_stats.live_bytes
        )

    def _check_budget(self, requested_bytes):
        self._budget.check(
            self.memory_stats.live_bytes,
            requested_bytes,
        )

    def _track_array(self, array):
        array._session_managed = True
        return self._memory.track(array)

    def upload(self, data):
        self._ensure_open()

        if self.memory_limit_bytes is None:
            return self._track_array(
                self._device.array(data)
            )

        import numpy as np

        host = np.asarray(data, dtype=np.float32)

        if host.ndim == 0:
            raise ValueError("Scalar arrays are not supported")

        if host.size == 0:
            raise ValueError("Empty arrays are not supported")

        if host.size > 2**31 - 1:
            raise ValueError("Array exceeds supported size")

        self._check_budget(host.nbytes)

        return self._track_array(
            self._device.array(host)
        )

    def _validate(self, array):
        if not isinstance(array, Array):
            raise TypeError("Expected a Cud4All Array")

        if array._backend is not self._device._backend:
            raise ValueError(
                "Array belongs to another session"
            )

        if not self._memory.contains(array):
            raise ValueError(
                "Array is not registered in this session"
            )

    def execute(self, operation, a, b):
        self._ensure_open()
        self._validate(a)
        self._validate(b)

        if self.memory_limit_bytes is not None:
            if operation in ("add", "multiply"):
                if a.shape != b.shape:
                    raise ValueError(
                        "Elementwise operations require equal shapes"
                    )

                self._check_budget(a.size * 4)

            elif operation == "matmul":
                if a.ndim != 2 or b.ndim != 2:
                    raise ValueError(
                        "Matrix multiplication requires 2D arrays"
                    )

                if a.shape[1] != b.shape[0]:
                    raise ValueError("Incompatible matrix shapes")

                result_size = a.shape[0] * b.shape[1]

                if result_size > 2**31 - 1:
                    raise ValueError("Result exceeds supported size")

                self._check_budget(result_size * 4)

        if operation == "add":
            return self._track_array(a._elementwise(b, "add"))

        if operation == "multiply":
            return self._track_array(a._elementwise(b, "multiply"))

        if operation == "matmul":
            return self._track_array(a._matmul(b))

        raise ValueError("Unsupported operation")

    def download(self, array):
        self._ensure_open()
        self._validate(array)
        return array.numpy()

    def synchronize(self):
        self._ensure_open()
        self._device.synchronize()


    @property
    def closed(self):
        return self._closed

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("Persistent session is closed")

    def close(self):
        if self._closed:
            return

        try:
            self._device.synchronize()
        finally:
            self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except Exception as cleanup_error:
                if hasattr(exc_value, "add_note"):
                    exc_value.add_note(
                        f"Session cleanup failed: {cleanup_error}"
                    )

        return False
