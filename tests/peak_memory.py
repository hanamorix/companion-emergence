"""How much Python memory a call needs at its peak, for tests that something streams instead of loading a whole file."""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable


def lowest_peak_bytes(call: Callable[[], object], *, tries: int = 3) -> int:
    """The lowest peak of ``tries`` runs of ``call``.

    tracemalloc counts the whole process, so one run's peak can hold something unrelated. What the call needs every
    time is in every peak. Memory needed only on the first run (a cache being filled) is left out too.
    """
    peaks = []
    for _ in range(tries):
        tracemalloc.start()
        try:
            call()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    return min(peaks)
