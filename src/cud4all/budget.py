"""Logical memory budget for persistent compute sessions."""


class MemoryBudgetExceeded(MemoryError):
    """Raised when an allocation exceeds the logical budget."""

    def __init__(self, limit_bytes, live_bytes, requested_bytes):
        self.limit_bytes = limit_bytes
        self.live_bytes = live_bytes
        self.requested_bytes = requested_bytes
        self.available_bytes = max(0, limit_bytes - live_bytes)

        super().__init__(
            f"Memory budget exceeded: "
            f"requested={requested_bytes} bytes, "
            f"available={self.available_bytes} bytes, "
            f"live={live_bytes} bytes, "
            f"limit={limit_bytes} bytes"
        )


class MemoryBudget:
    """Validate allocations against an optional logical limit."""

    def __init__(self, limit_bytes=None):
        if limit_bytes is not None:
            self._validate_bytes(limit_bytes, "limit_bytes")

        self._limit_bytes = limit_bytes

    @staticmethod
    def _validate_bytes(value, name):
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")

        if value < 0:
            raise ValueError(f"{name} must be non-negative")

    @property
    def limit_bytes(self):
        return self._limit_bytes

    def available_bytes(self, live_bytes):
        self._validate_bytes(live_bytes, "live_bytes")

        if self._limit_bytes is None:
            return None

        return max(0, self._limit_bytes - live_bytes)

    def check(self, live_bytes, requested_bytes):
        self._validate_bytes(live_bytes, "live_bytes")
        self._validate_bytes(requested_bytes, "requested_bytes")

        if self._limit_bytes is None:
            return

        if live_bytes + requested_bytes > self._limit_bytes:
            raise MemoryBudgetExceeded(
                self._limit_bytes,
                live_bytes,
                requested_bytes,
            )
