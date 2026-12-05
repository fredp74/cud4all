"""Logical memory accounting for persistent compute arrays."""

from dataclasses import dataclass
from weakref import ref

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
        self._arrays = {}
        self._live_bytes = 0
        self._peak_bytes = 0
        self._total_allocated_bytes = 0

    def track(self, array):
        if not isinstance(array, Array):
            raise TypeError("Expected a Cud4All Array")

        key = id(array)

        existing = self._arrays.get(key)

        if existing is not None and existing[0]() is array:
            return array

        size = array.nbytes
        owner = ref(self)

        def collected(reference):
            tracker = owner()

            if tracker is None:
                return

            entry = tracker._arrays.get(key)

            if entry is not None and entry[0] is reference:
                del tracker._arrays[key]
                tracker._live_bytes -= entry[1]

        reference = ref(array, collected)

        self._arrays[key] = (reference, size)
        self._live_bytes += size
        self._total_allocated_bytes += size

        self._peak_bytes = max(
            self._peak_bytes,
            self._live_bytes,
        )

        return array

    def contains(self, array):
        if not isinstance(array, Array):
            return False

        entry = self._arrays.get(id(array))

        return entry is not None and entry[0]() is array

    def snapshot(self):
        return MemoryStats(
            live_arrays=len(self._arrays),
            live_bytes=self._live_bytes,
            peak_bytes=self._peak_bytes,
            total_allocated_bytes=self._total_allocated_bytes,
        )
