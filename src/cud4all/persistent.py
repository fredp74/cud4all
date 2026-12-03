"""Experimental persistent compute session."""

from .device import device
from .array import Array
from .memory import MemoryTracker


class PersistentSession:
    """Keep compute arrays on a single backend."""

    def __init__(self, backend="cpu"):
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

    def upload(self, data):
        self._ensure_open()
        return self._memory.track(
            self._device.array(data)
        )

    def _validate(self, array):
        if not isinstance(array, Array):
            raise TypeError("Expected a Cud4All Array")

        if array._backend is not self._device._backend:
            raise ValueError(
                "Array belongs to another session"
            )

    def execute(self, operation, a, b):
        self._ensure_open()
        self._validate(a)
        self._validate(b)

        if operation == "add":
            return self._memory.track(a + b)

        if operation == "multiply":
            return self._memory.track(a * b)

        if operation == "matmul":
            return self._memory.track(a @ b)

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
