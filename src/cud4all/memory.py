"""Logical memory accounting for persistent compute arrays."""

from dataclasses import dataclass
from weakref import WeakKeyDictionary

from .array import Array


@dataclass(frozen=True)
class MemoryStats:
    live_arrays: int
    live_bytes: int
    peak_bytes: int
    total_allocated_bytes: int


class MemoryTracker:
    """Track logical array sizes without owning their buffers."""

    def __init__(self):
        self._arrays = WeakKeyDictionary()
        self._peak_bytes = 0
        self._total_allocated_bytes = 0

    def track(self, array):
        if not isinstance(array, Array):
            raise TypeError("Expected a Cud4All Array")

        if array in self._arrays:
            return array

        size = array.nbytes

        self._arrays[array] = size
        self._total_allocated_bytes += size

        self._peak_bytes = max(
            self._peak_bytes,
            sum(self._arrays.values()),
        )

        return array

    def snapshot(self):
        sizes = tuple(self._arrays.values())

        return MemoryStats(
            live_arrays=len(sizes),
            live_bytes=sum(sizes),
            peak_bytes=self._peak_bytes,
            total_allocated_bytes=self._total_allocated_bytes,
        )
